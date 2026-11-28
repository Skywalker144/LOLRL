"""Read local mesh, skeleton, animation and texture files into a self-contained GLB."""
from collections import defaultdict
from dataclasses import dataclass
from io import BytesIO
import json
import math
import struct

import numpy as np
from PIL import Image


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unpack(fmt, data, offset):
    require(0 <= offset <= len(data)-struct.calcsize("<"+fmt), "截断的二进制字段")
    return struct.unpack_from("<"+fmt, data, offset)


def array(data, dtype, count, offset):
    dtype = np.dtype(dtype)
    require(count >= 0 and 0 <= offset <= len(data)-count*dtype.itemsize, "截断的二进制数组")
    return np.frombuffer(data, dtype, count=count, offset=offset)


def text_field(data):
    return data.split(b"\0", 1)[0].decode("utf-8", errors="replace")


@dataclass
class Submesh:
    name: str
    start: int
    count: int
    indices: np.ndarray


def parse_skn(data):
    magic, major, minor = unpack("IHH", data, 0)
    require(magic == 0x00112233 and (major, minor) in {(0, 1), (1, 1), (2, 1), (4, 1)},
            "不支持的 SKN 版本")
    offset, flags, stride = 8, 0, 52
    ranges = []
    if major:
        count, = unpack("I", data, offset)
        offset += 4
        require(count <= (len(data)-offset)//80, "截断的 SKN 材质表")
        for _ in range(count):
            start, verts, first, indices = unpack("4i", data, offset+64)
            ranges.append((text_field(data[offset:offset+64]), start, verts, first, indices))
            offset += 80
    if major == 4:
        flags, index_count, vertex_count, stride, kind = unpack("5I", data, offset)
        require((kind, stride) in {(0, 52), (1, 56), (2, 72)}, "不支持的 SKN 顶点布局")
        offset += 60
        if flags & 1:
            length, = unpack("H", data, offset)
            offset += 2+length
    else:
        index_count, vertex_count = unpack("2I", data, offset)
        offset += 8
    if not major:
        ranges.append(("default", 0, vertex_count, 0, index_count))
    indices = array(data, "<u2", index_count, offset)
    dtype = np.dtype(dict(names=["position", "joints", "weights", "normal", "uv"],
                          formats=[("<f4", 3), ("u1", 4), ("<f4", 4), ("<f4", 3), ("<f4", 2)],
                          offsets=[0, 12, 16, 32, 44], itemsize=stride))
    vertices = array(data, dtype, vertex_count, offset+index_count*2)
    require(len(vertices) and ranges, "空 SKN")
    meshes = []
    for name, start, count, first, length in ranges:
        require(0 <= start < start+count <= len(vertices) and 0 <= first < first+length <= len(indices)
                and length % 3 == 0, f"无效的 SKN 材质范围 {name}")
        faces = indices[first:first+length].astype(np.int32) - (0 if flags & 2 else start)
        require(np.all((0 <= faces) & (faces < count)), f"SKN 索引超出材质范围 {name}")
        meshes.append(Submesh(name, start, count, faces.astype("<u2")))
    return vertices, meshes


def elf_hash(name):
    result = 0
    for value in name.lower().encode("utf-8"):
        result = ((result << 4)+value) & 0xffffffff
        high = result & 0xf0000000
        result ^= high ^ (high >> 24)
    return result


def normalized(rotation):
    length = np.linalg.norm(rotation, axis=-1, keepdims=True)
    require(np.all(np.isfinite(length) & (length > 1e-9)), "无效的旋转四元数")
    return np.array(rotation) / length


def transform(position, rotation, scale):
    x, y, z, w = normalized(rotation)
    matrix = np.eye(4)
    matrix[:3, :3] = np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ]) * np.array(scale)
    matrix[:3, 3] = position
    return matrix


def decompose(matrix):
    axes = matrix[:3,:3]
    scale = np.linalg.norm(axes, axis=0)
    require(np.all(scale > 1e-9), "不可分解的 SKL 骨骼变换")
    if np.linalg.det(axes) < 0:
        scale[0] *= -1
    r = axes/scale
    # Choose the largest quaternion term to avoid division near zero.
    terms = np.array([1+r[0,0]-r[1,1]-r[2,2], 1-r[0,0]+r[1,1]-r[2,2],
                      1-r[0,0]-r[1,1]+r[2,2], 1+np.trace(r)])
    k = int(terms.argmax())
    q = math.sqrt(terms[k])*.5
    d = 4*q
    if k == 0:
        rotation = [q, (r[1,0]+r[0,1])/d, (r[2,0]+r[0,2])/d, (r[2,1]-r[1,2])/d]
    elif k == 1:
        rotation = [(r[1,0]+r[0,1])/d, q, (r[2,1]+r[1,2])/d, (r[0,2]-r[2,0])/d]
    elif k == 2:
        rotation = [(r[2,0]+r[0,2])/d, (r[2,1]+r[1,2])/d, q, (r[1,0]-r[0,1])/d]
    else:
        rotation = [(r[2,1]-r[1,2])/d, (r[0,2]-r[2,0])/d, (r[1,0]-r[0,1])/d, q]
    return matrix[:3,3], normalized(rotation), scale


@dataclass
class Joint:
    id: int
    parent: int
    name: str
    hash: int
    position: tuple
    rotation: tuple
    scale: tuple
    inverse_bind: np.ndarray


def parse_skl(data):
    joints = []
    if data.startswith(b"r3d2sklt"):
        version, count = unpack("2I", data, 8)
        require(version in (1, 2), "不支持的旧版 SKL")
        if count == 0 or 16+88*count > len(data):
            # Some writers place a designer ID before the count.
            count, = unpack("I", data, 16)
            offset = 20
        else:
            offset = 16
        require(0 < count <= (len(data)-offset)//88, "截断的旧版 SKL 骨骼表")
        globals_, names, parents = [], [], []
        for i in range(count):
            at = offset+88*i
            names.append(text_field(data[at:at+32]))
            parent, _, *rows = unpack("if12f", data, at+32)
            parents.append(parent)
            matrix = np.eye(4)
            matrix[:3] = np.array(rows).reshape(3, 4)
            globals_.append(matrix)
        for i,(name,parent) in enumerate(zip(names, parents)):
            require(-1 <= parent < count and parent != i, "无效的旧版 SKL 父骨骼")
            inverse_bind = np.linalg.inv(globals_[i])
            local = np.linalg.solve(globals_[parent],globals_[i]) if parent >= 0 else globals_[i]
            position, rotation, scale = decompose(local)
            joints.append(Joint(i, parent, name, elf_hash(name), position, rotation, scale, inverse_bind))
        end = offset+88*count
        influences = list(range(count))
        if version == 2:
            size, = unpack("I", data, end)
            influences = array(data, "<u4", size, end+4).tolist()
    else:
        _, token, version, _, count, size, offset, _, influence_offset = unpack("IIIHHIiii", data, 0)
        require(token == 0x22fd4fc3 and version == 0 and offset > 0, "不支持的 SKL 版本")
        require(0 < count <= (len(data)-offset)//100, "截断的 SKL 骨骼表")
        for i in range(count):
            at = offset+100*i
            _, joint_id, parent, _, name_hash, _ = unpack("HhhHIf", data, at)
            values = unpack("20f", data, at+16)
            relative, = unpack("i", data, at+96)
            name_at = at+96+relative
            require(0 <= name_at < len(data), "截断的 SKL 骨骼名称")
            name = text_field(data[name_at:])
            inverse_bind = transform(values[10:13], values[16:20], values[13:16])
            joints.append(Joint(joint_id, parent, name, name_hash or elf_hash(name), values[:3],
                                normalized(values[6:10]), values[3:6], inverse_bind))
        influences = array(data, "<i2", size, influence_offset).tolist() if size else [j.id for j in joints]
    return joints, influences


def quantized_quat(raw):
    bits = int.from_bytes(raw, "little")
    values = [((bits >> shift) & 32767)*math.sqrt(2)/32767-math.sqrt(.5) for shift in (30,15,0)]
    values.insert((bits >> 45) & 3, math.sqrt(max(0, 1-sum(x*x for x in values))))
    return normalized(values)


def parse_anm(data):
    magic, version = unpack("8sI", data, 0)
    if magic == b"r3d2canm" and version in (1, 2, 3):
        return parse_compressed(data)
    require(magic == b"r3d2anmd" and version in (3, 4, 5), "不支持的 ANM 版本")
    if version == 3:
        _, tracks, frames, fps = unpack("4I", data, 12)
        require(frames > 0 and fps > 0 and tracks <= (len(data)-28)//(36+28*frames),
                "截断的 ANM v3 动画表")
        result = {}
        times = np.arange(frames)/fps
        offset = 28
        for _ in range(tracks):
            name = text_field(data[offset:offset+32])
            values = array(data, "<f4", frames*7, offset+36).reshape(-1,7)
            hash_id = elf_hash(name)
            result[hash_id] = {"translation": (times, values[:,4:]), "rotation": (times, normalized(values[:,:4]))}
            offset += 36+28*frames
        return result
    tracks, frames, dt, hashes, _, _, vectors, rotations, keys = unpack("IIf6i", data, 28)
    require(tracks > 0 and frames > 0 and math.isfinite(dt) and dt > 0, "无效的 ANM 长度")
    quat_end = hashes if version == 5 else keys
    stride = 6 if version == 5 else 16
    require(0 < vectors < rotations < quat_end <= keys and (rotations-vectors)%12 == 0
            and (quat_end-rotations)%stride == 0, "无效的 ANM 数据偏移")
    vector_values = array(data, "<f4", (rotations-vectors)//4, vectors+12).reshape(-1,3)
    if version == 5:
        track_hashes = array(data, "<u4", (keys-hashes)//4, hashes+12)
        require((keys-hashes)%4 == 0 and len(track_hashes)<=tracks, "无效的 ANM 骨骼哈希表")
        rotation_values = np.array([quantized_quat(data[i:i+6])
                                    for i in range(rotations+12,quat_end+12,6)])
        values = array(data, "<u2", tracks*frames*3, keys+12).reshape(frames,tracks,3)
        by_hash = {int(h): values[:,i,:] for i,h in enumerate(track_hashes)}
    else:
        rotation_values = normalized(array(data, "<f4", (keys-rotations)//4, rotations+12).reshape(-1,4))
        dtype = np.dtype([("hash","<u4"),("keys","<u2",(3,)),("pad","<u2")])
        values = array(data, dtype, tracks*frames, keys+12).reshape(frames,tracks)
        by_hash = defaultdict(lambda: np.zeros((frames,3), dtype=np.uint16))
        for frame_index,row in enumerate(values):
            for item in row:
                by_hash[int(item["hash"])][frame_index] = item["keys"]
    times = np.arange(frames)*dt
    result = {}
    for hash_id,palette in by_hash.items():
        require(np.max(palette[:,:2])<len(vector_values) and np.max(palette[:,2])<len(rotation_values),
                "ANM 关键帧索引超出查找表")
        result[hash_id] = {"translation": (times, vector_values[palette[:,0]]),
                           "scale": (times, vector_values[palette[:,1]]),
                           "rotation": (times, rotation_values[palette[:,2]])}
    return result


def parse_compressed(data):
    tracks, frames, _, duration = unpack("IIif", data, 24)
    bounds = np.array(unpack("12f", data, 68)).reshape(4,3)
    frames_at, _, hashes_at = unpack("3i", data, 116)
    require(0 < duration and math.isfinite(duration) and frames_at > 0 and hashes_at > 0,
            "无效的压缩 ANM 头")
    hashes = array(data, "<u4", tracks, hashes_at+12)
    keys = array(data, "<u2", frames*5, frames_at+12).reshape(-1,5)
    channels = defaultdict(lambda: defaultdict(dict))
    for tick, key, *raw in keys:
        channel, joint = int(key) >> 14, int(key) & 0x3fff
        require(channel < 3 and joint < len(hashes), "无效的压缩 ANM 关键帧")
        if channel == 0:
            value = quantized_quat(struct.pack("<3H", *raw))
        else:
            low, high = bounds[(channel-1)*2:channel*2]
            value = low+(high-low)*np.asarray(raw, dtype=float)/65535
        channels[int(hashes[joint])][("rotation","translation","scale")[channel]][int(tick)] = value
    result = {}
    for hash_id,by_name in channels.items():
        result[hash_id] = {}
        for name,values in by_name.items():
            ticks = sorted(values)
            if ticks[0] != 0:
                values[0] = values[ticks[0]]
                ticks.insert(0, 0)
            if ticks[-1] != 65535:
                values[65535] = values[ticks[-1]]
                ticks.append(65535)
            result[hash_id][name] = (np.array(ticks)*duration/65535, np.array([values[t] for t in ticks]))
    return result


def texture_png(data):
    if data.startswith(b"TEX\0"):
        width, height, _, kind, resource, _ = unpack("HH4B", data, 4)
        require(width and height and resource in (0, 2), "不支持的 TEX 资源类型")
        if kind == 20:
            size = width*height*4
            require(len(data)>=12+size, "截断的 TEX BGRA 贴图")
            image = Image.frombytes("RGBA", (width,height), data[-size:], "raw", "BGRA")
        else:
            block = {10: 8, 11: 8, 12: 16, 13: 16}.get(kind)
            require(block is not None, f"不支持的 TEX 压缩格式 {kind}")
            size = ((width+3)//4)*((height+3)//4)*block
            require(len(data)>=12+size, "截断的 TEX 压缩贴图")
            fourcc = b"DXT1" if block==8 else b"DX10" if kind==13 else b"DXT5"
            header = struct.pack("<7I11I2I4s5I5I",124,0x81007,height,width,size,0,1,*([0]*11),
                                 32,4,fourcc,*([0]*5),0x1000,0,0,0,0)
            dx10 = struct.pack("<5I",99,3,0,1,0) if kind==13 else b""
            image = Image.open(BytesIO(b"DDS "+header+dx10+data[-size:])).convert("RGBA")
    else:
        image = Image.open(BytesIO(data)).convert("RGBA")
    png = BytesIO()
    image.save(png, format="PNG")
    return png.getvalue()


class Gltf:
    def __init__(self):
        self.binary = bytearray()
        self.doc = {"asset":{"version":"2.0","generator":"LOLRL asset pipeline"},
                    **{key:[] for key in ("bufferViews","accessors","nodes","materials","meshes")}}

    def view(self, data, target=None):
        binary = self.binary
        binary.extend(b"\0"*(-len(binary)%4))
        view = {"buffer":0,"byteOffset":len(binary),"byteLength":len(data)}
        if target:
            view["target"] = target
        binary.extend(data)
        self.doc["bufferViews"].append(view)
        return len(self.doc["bufferViews"])-1

    def accessor(self, values, kind, dtype="<f4", target=None, bounds=False):
        values = np.asarray(values, dtype=dtype)
        require(len(values) and np.isfinite(values).all(), "无效的 glTF 存取器")
        accessor = dict(bufferView=self.view(values.tobytes(),target), count=len(values), type=kind,
                        componentType={"<f4":5126,"<u2":5123}[dtype])
        if bounds:
            accessor.update(min=np.atleast_1d(values.min(axis=0)).tolist(),
                            max=np.atleast_1d(values.max(axis=0)).tolist())
        self.doc["accessors"].append(accessor)
        return len(self.doc["accessors"])-1

    def material(self, name, png=None):
        pbr = dict(metallicFactor=.09, roughnessFactor=.77)
        material = dict(name=name, pbrMetallicRoughness=pbr, doubleSided=True)
        if png:
            images = self.doc.setdefault("images",[])
            textures = self.doc.setdefault("textures",[])
            images.append(dict(bufferView=self.view(png),mimeType="image/png"))
            pbr["baseColorTexture"] = {"index":len(textures)}
            textures.append({"source":len(images)-1})
            material.update(alphaMode="MASK",alphaCutoff=.45)
        self.doc["materials"].append(material)
        return len(self.doc["materials"])-1

    def write(self):
        self.doc["buffers"] = [{"byteLength":len(self.binary)}]
        payload = json.dumps(self.doc, separators=(",",":"), allow_nan=False).encode()
        payload += b" "*(-len(payload)%4)
        self.binary.extend(b"\0"*(-len(self.binary)%4))
        chunks = struct.pack("<I4s",len(payload),b"JSON")+payload
        chunks += struct.pack("<I4s",len(self.binary),b"BIN\0")+self.binary
        return struct.pack("<4sII",b"glTF",2,12+len(chunks))+chunks


def build_glb(skn, skl, animations, textures):
    vertices, meshes = parse_skn(skn)
    joints, influences = parse_skl(skl)
    by_id = {joint.id:i for i,joint in enumerate(joints)}
    require(len(by_id)==len(joints) and all(j.id>=0 for j in joints), "无效或重复的 SKL 骨骼 ID")
    require(all(i in by_id for i in influences) and len(joints)<=65535, "无效的 SKL 权重映射")
    gltf = Gltf()
    doc = gltf.doc
    nodes = doc["nodes"]
    for joint in joints:
        nodes.append(dict(name=joint.name,translation=list(joint.position), rotation=list(joint.rotation),
                          scale=list(joint.scale)))
    roots = []
    for i,joint in enumerate(joints):
        if joint.parent < 0:
            roots.append(i)
        else:
            ancestor, seen = joint.parent, {joint.id}
            while ancestor >= 0:
                require(ancestor in by_id and ancestor not in seen, "无效或成环的 SKL 骨骼层级")
                seen.add(ancestor)
                ancestor = joints[by_id[ancestor]].parent
            nodes[by_id[joint.parent]].setdefault("children", []).append(i)
    weights = vertices["weights"].copy()
    require(np.isfinite(weights).all() and (weights>=0).all(), "无效的 SKN 权重")
    indices = vertices["joints"].copy()
    indices[weights==0] = 0
    require(len(influences) and np.max(indices)<len(influences), "SKN 关节索引超出 SKL 权重表")
    total = weights.sum(axis=1)
    weights[total==0,0] = 1
    weights /= weights.sum(axis=1,keepdims=True)
    bone_ids = np.array([by_id[id_] for id_ in influences],dtype="<u2")[indices]
    primitives = []
    for mesh in meshes:
        sl = slice(mesh.start,mesh.start+mesh.count)
        normals = vertices["normal"][sl].copy()
        norm = np.linalg.norm(normals,axis=1)
        normals[norm==0] = (0,1,0)
        normals /= np.linalg.norm(normals,axis=1,keepdims=True)
        attributes = {
            "POSITION": gltf.accessor(vertices["position"][sl],"VEC3",target=34962,bounds=True),
            "NORMAL": gltf.accessor(normals,"VEC3",target=34962),
            "TEXCOORD_0": gltf.accessor(vertices["uv"][sl],"VEC2",target=34962),
            "JOINTS_0": gltf.accessor(bone_ids[sl],"VEC4","<u2",target=34962),
            "WEIGHTS_0": gltf.accessor(weights[sl],"VEC4",target=34962),
        }
        png = textures.get(mesh.name.lower(),textures.get("*"))
        primitives.append(dict(attributes=attributes,indices=gltf.accessor(mesh.indices,"SCALAR","<u2",34963),
                               material=gltf.material(mesh.name,png)))
    doc["meshes"].append({"primitives":primitives})
    matrices = [joint.inverse_bind.T.flatten() for joint in joints]
    skeleton, mesh_node = len(nodes), len(nodes)+1
    doc["skins"] = [dict(joints=list(range(len(joints))),skeleton=skeleton,
                         inverseBindMatrices=gltf.accessor(matrices,"MAT4"))]
    nodes.extend([dict(name="rig",children=roots),dict(name="fighter_mesh",mesh=0,skin=0)])
    doc.update(scenes=[dict(nodes=[skeleton,mesh_node])],scene=0)
    by_hash = {value:i for i,j in enumerate(joints) for value in (j.hash,elf_hash(j.name))}
    for name,data in animations.items():
        channels, samplers = [], []
        for hash_id,tracks in parse_anm(data).items():
            if hash_id not in by_hash:
                continue
            for path,(times,values) in tracks.items():
                channels.append(dict(sampler=len(samplers),target=dict(node=by_hash[hash_id],path=path)))
                if path=="rotation":
                    values = values.copy()
                    for i in range(1,len(values)):
                        if np.dot(values[i-1],values[i])<0:
                            values[i] *= -1
                samplers.append(dict(input=gltf.accessor(times,"SCALAR",bounds=True),
                                     output=gltf.accessor(values,"VEC4" if path=="rotation" else "VEC3"),
                                     interpolation="LINEAR"))
        require(channels, f"动画 {name} 与 SKL 没有匹配的骨骼")
        doc.setdefault("animations",[]).append(dict(name=name,samplers=samplers,channels=channels))
    return gltf.write()


def glb_json(data):
    magic, version, total = unpack("4sII", data, 0)
    size, chunk = unpack("I4s", data, 12)
    require(magic==b"glTF" and version==2 and total==len(data) and chunk==b"JSON" and 20+size<=total,
            "无效的 GLB 2.0 文件")
    doc = json.loads(data[20:20+size])
    require(doc.get("asset",{}).get("version")=="2.0" and doc.get("meshes"), "GLB 没有可渲染的模型")
    for key in ("images","buffers"):
        for item in doc.get(key,[]):
            require("uri" not in item or item["uri"].startswith("data:"), "GLB 需要内嵌纹理和缓冲区")
    unsupported = {"KHR_draco_mesh_compression","EXT_meshopt_compression","KHR_texture_basisu"}
    require(not unsupported.intersection(doc.get("extensionsRequired",[])), "GLB 需要额外的浏览器解码器")
    return doc
