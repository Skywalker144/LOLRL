from io import BytesIO
import json
import struct

import numpy as np
from PIL import Image
import pytest

from scripts import fetch_lol_assets
from scripts.fetch_lol_assets import main
from scripts.lol_asset_formats import build_glb, elf_hash, glb_json, parse_anm, parse_skl, parse_skn, texture_png


def mesh_file():
    index = struct.pack("<3H", 0, 1, 2)
    verts = b"".join(struct.pack("<3f4B4f3f2f", x, y, 0, joint, 99, 99, 99,
                                 1, 0, 0, 0, 0, 0, 1, float(x!=0), float(y==0))
                     for x,y,joint in ((-40,0,0),(40,0,0),(0,205,1)))
    return struct.pack("<I2H2I", 0x112233, 0, 1, 3, 3) + index + verts


def rig_file():
    names = b"root\0tip\0"
    header = struct.pack("<IIIHHI11i", 268+len(names),0x22fd4fc3,0,0,2,2,64,0,264,*([0]*8))
    def bone(index, parent, name, y, string):
        offset = 64+index*100
        local = (0,y,0,1,1,1,0,0,0,1)
        inverse = (0,-y,0,1,1,1,0,0,0,1)
        return struct.pack("<HhhHIf20fi",0,index,parent,0,elf_hash(name),20,
                           *local,*inverse,268+string-(offset+96))
    return header + bone(0,-1,"root",0,0) + bone(1,0,"tip",105,5) + struct.pack("<2h",0,1) + names


def animation_file():
    key = (0,0,0,1)
    return struct.pack("<8s5I32sI14f", b"r3d2anmd",3,0,1,2,30,b"tip",0,
                       *key,0,105,0,*key,18,105,0)


def texture_file():
    return struct.pack("<4s2H4B",b"TEX\0",1,1,0,20,0,0)+bytes((30,60,240,255))


def synthetic_bundle(root):
    root.mkdir(parents=True, exist_ok=True)
    description = dict(skn="mesh.skn",skl="model.skl",clips={"original_idle":"move.anm"},
                       textures={"*":"red.tex"},icons={"portrait":"red.tex"},
                       animations={"idle":"original_idle"},transform={"yaw":.3})
    for name,payload in dict(zip(("mesh.skn","model.skl","move.anm","red.tex"),
                                 (mesh_file(),rig_file(),animation_file(),texture_file()))).items():
        (root/name).write_bytes(payload)
    source = root/"source.json"
    source.write_text(json.dumps(description))
    return source


def test_skn_skl_and_legacy_anm_fields():
    vertices, ranges = parse_skn(mesh_file())
    assert vertices["position"][-1].tolist() == [0,205,0]
    assert ranges[0].indices.tolist() == [0,1,2]
    joints, mapping = parse_skl(rig_file())
    assert [(j.name,j.parent) for j in joints] == [("root",-1),("tip",0)]
    assert mapping == [0,1]
    assert joints[1].inverse_bind[1,3] == -105
    times, values = parse_anm(animation_file())[elf_hash("TIP")]["translation"]
    np.testing.assert_allclose(times,[0,1/30])
    assert values[-1].tolist() == [18,105,0]


@pytest.mark.parametrize("version",[4,5])
def test_palette_animations(version):
    hash_id = elf_hash("root")
    prefix = 64
    vectors = struct.pack("<6f",0,0,0,1,1,1)
    bits = 3<<45 | 16384<<30 | 16384<<15 | 16384
    rotations = bits.to_bytes(6,"little") if version==5 else struct.pack("<4f",0,0,0,1)
    hashes = struct.pack("<I",hash_id) if version==5 else b""
    keys = struct.pack("<3H",0,1,0) if version==5 else struct.pack("<I4H",hash_id,0,1,0,0)
    vector_at, rotate_at = prefix-12,prefix+len(vectors)-12
    hash_at = rotate_at+len(rotations)
    header = struct.pack("<8s7If6i",b"r3d2anmd",version,0,0,0,0,1,2,.05,
                         hash_at if hashes else 0,0,0,vector_at,rotate_at,hash_at+len(hashes))
    assert len(header)==prefix
    channels = parse_anm(header+vectors+rotations+hashes+keys*2)[hash_id]
    np.testing.assert_allclose(channels["scale"][1],[[1,1,1]]*2)
    np.testing.assert_allclose(channels["rotation"][1],[[0,0,0,1]]*2,atol=.00003)


def test_sparse_compressed_anm():
    header = bytearray(128)
    struct.pack_into("<8s7I2f", header,0,b"r3d2canm",3,0,0,0,1,2,0,.5,30)
    struct.pack_into("<12f",header,68,0,0,0,10,20,30,1,1,1,2,2,2)
    struct.pack_into("<3i",header,116,120,140,116)
    keys = struct.pack("<10H",0,1<<14,0,0,0,65535,1<<14,65535,0,65535)
    tracks = parse_anm(header+struct.pack("<I",elf_hash("root"))+keys)
    times, values = tracks[elf_hash("root")]["translation"]
    assert times.tolist() == [0,.5]
    assert values.tolist() == [[0,0,0],[10,0,30]]


@pytest.mark.parametrize("kind",[10,12,20])
def test_texture_bgra_dxt1_dxt5(kind):
    if kind==20:
        tex = texture_file()
        expected = (240,60,30,255)
    else:
        color = struct.pack("<2HI",0xf800,0,0)
        alpha = struct.pack("<2B6x",211,25)
        tex = struct.pack("<4s2H4B",b"TEX\0",3,2,0,kind,0,0)+(alpha if kind==12 else b"")+color
        expected = (255,0,0,211 if kind==12 else 255)
    with Image.open(BytesIO(texture_png(tex))) as im:
        assert im.getpixel((0,0)) == expected


def test_glb_layout_has_local_texture_skin_and_animation():
    doc = glb_json(build_glb(mesh_file(),rig_file(),{"idle":animation_file()},{"*":texture_png(texture_file())}))
    skin, = doc["skins"]
    assert len(skin["joints"])==2
    assert doc["accessors"][skin["inverseBindMatrices"]]["type"]=="MAT4"
    primitive = doc["meshes"][0]["primitives"][0]
    assert {"POSITION","JOINTS_0","WEIGHTS_0"} <= primitive["attributes"].keys()
    assert doc["images"][0]["mimeType"]=="image/png"
    assert all("uri" not in view for view in doc["buffers"]+doc["images"])
    channels = doc["animations"][0]["channels"]
    assert {(c["target"]["node"],c["target"]["path"]) for c in channels} == {(1,"rotation"),(1,"translation")}


def test_convert_import_and_procedural_manifests(tmp_path):
    source = synthetic_bundle(tmp_path/"raw")
    args = ["--out",str(tmp_path/"out")]
    main(["--champion","test_guard","--source",str(source),"--python-only",*args])
    guard = tmp_path/"out"/"test_guard"
    manifest = json.loads((guard/"manifest.json").read_text())
    assert manifest["source"]=="python" and manifest["animations"]=={"idle":"original_idle"}
    assert manifest["transform"]=={"yaw":.3}
    assert (guard/"portrait.png").exists()
    main(["--champion","imported","--import-glb",str(guard/"model.glb"),*args])
    imported = tmp_path/"out"/"imported"
    assert (imported/"model.glb").read_bytes()==(guard/"model.glb").read_bytes()
    assert json.loads((imported/"manifest.json").read_text())["animations"]=={"idle":"original_idle"}
    main(["--champion","procedural","--procedural","--skin","base","--patch","latest",*args])
    fallback = tmp_path/"out"/"procedural"
    manifest = json.loads((fallback/"manifest.json").read_text())
    assert manifest["source"]=="procedural" and manifest["model"] is None and not manifest["icons"]
    assert not (fallback/"model.glb").exists()


def test_missing_asset_mode_shows_choices_without_writing(tmp_path, capsys):
    out = tmp_path/"output"
    with pytest.raises(SystemExit) as error:
        main(["--champion","ahri","--out",str(out)])
    assert error.value.code == 2
    assert "请选择 --source、--asset-root、--import-glb" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("direct",[False,True])
def test_asset_directory_selects_champion_and_converts_source(tmp_path,direct):
    root, out = tmp_path/"authorized", tmp_path/"output"
    champion = root/"camille"
    synthetic_bundle(champion)
    # Source mappings win over autodiscovery for the same slot.
    Image.new("RGB",(1,1),color="blue").save(champion/"portrait.png")
    Image.new("RGB",(1,1),color="red").save(champion/"q.jpg")
    (root/"darius").mkdir()
    main(["--champion","camille","--asset-root",str(champion if direct else root),
          "--out",str(out),"--python-only"])
    manifest = json.loads((out/"camille"/"manifest.json").read_text())
    assert manifest["source"]=="python" and manifest["champion"]=="camille"
    assert manifest["icons"]=={"portrait":"portrait.png","q":"q.png"}
    with Image.open(out/"camille"/"portrait.png") as icon:
        assert icon.getpixel((0,0))==(240,60,30,255)
    with Image.open(out/"camille"/"q.png") as icon:
        assert icon.format=="PNG" and icon.getpixel((0,0))[0]>240
    assert glb_json((out/"camille"/"model.glb").read_bytes())["images"][0]["mimeType"]=="image/png"
    assert list(out.iterdir())==[out/"camille"]


def test_asset_directory_discovers_glb_and_both_forms_icons(tmp_path):
    folder = tmp_path/"jayce"
    folder.mkdir()
    model = build_glb(mesh_file(),rig_file(),{}, {})
    (folder/"model.glb").write_bytes(model)
    keys = ("q","hammer_q","hammer_w","hammer_e","hammer_r")
    for key in keys:
        Image.new("RGB",(1,1),color="green").save(folder/f"{key}.png")
    out = tmp_path/"out"
    main(["--champion","jayce","--asset-root",str(folder),"--out",str(out)])
    manifest = json.loads((out/"jayce"/"manifest.json").read_text())
    assert manifest["model"]=="model.glb"
    assert manifest["icons"]=={key:f"{key}.png" for key in keys}
    assert (out/"jayce"/"model.glb").read_bytes()==model


def test_asset_directory_rejects_mismatched_and_outside_manifests(tmp_path,capsys):
    root = tmp_path/"authorized"
    folder = root/"ahri"
    folder.mkdir(parents=True)
    outside = tmp_path/"source.json"
    outside.write_text(json.dumps(dict(champion="jayce")))
    copied = folder/"source.json"
    copied.write_bytes(outside.read_bytes())
    args = ["--champion","ahri","--asset-root",str(root),"--out",str(tmp_path/"out")]
    with pytest.raises(SystemExit):
        main(args)
    assert "清单英雄 ID 与 --champion 不符" in capsys.readouterr().err
    copied.unlink()
    copied.symlink_to(outside)
    with pytest.raises(SystemExit):
        main(args)
    assert "资产源清单超出英雄目录" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["--champion","jayce",*args[2:]])
    assert "找不到英雄资产目录" in capsys.readouterr().err
    assert not (tmp_path/"out").exists()


def test_remote_templates_use_manifest_relative_authorized_paths(tmp_path, monkeypatch):
    base = "https://example.invalid/lol/16.23.1/jayce/base/"
    glb = build_glb(mesh_file(),rig_file(),{}, {})
    responses = {
        base+"pack.json": json.dumps({"champion":"jayce","model":"mesh/model.glb",
                                     "icons":{"hammer_r":"icons/r.tex"}}).encode(),
        base+"mesh/model.glb": glb,
        base+"icons/r.tex": texture_file(),
    }
    requests = []

    def read(url):
        requests.append(url)
        return responses[url]

    monkeypatch.setattr(fetch_lol_assets,"read_web",read)
    out = tmp_path/"output"
    main(["--champion","jayce","--patch","16.23.1","--skin","base","--out",str(out),
          "--source","https://example.invalid/lol/{patch}/{champion}/{skin}/pack.json"])
    assert requests == list(responses)
    manifest = json.loads((out/"jayce"/"manifest.json").read_text())
    assert manifest["patch"]=="16.23.1" and manifest["icons"]=={"hammer_r":"hammer_r.png"}
    assert (out/"jayce"/"model.glb").read_bytes()==glb


@pytest.mark.parametrize("source",["ftp://example.invalid/file.json","//example.invalid/file.json",
                                   "https://user@example.invalid/file.json","https://example.invalid/file.json#bad",
                                   "https://example.invalid:99999/file.json"])
def test_invalid_source_urls_are_rejected_before_fetch(source,monkeypatch):
    monkeypatch.setattr(fetch_lol_assets,"read_web",lambda *_:pytest.fail("Invalid URL fetched"))
    with pytest.raises(ValueError):
        fetch_lol_assets.Bundle(source)


@pytest.mark.parametrize("entry",["../model.glb","//example.invalid/model.glb","https://example.invalid/model.glb",
                                  "%2e%2e/model.glb"])
def test_relative_bundle_entries_cannot_leave_source_directory(entry,monkeypatch):
    def read(url):
        assert url=="https://example.invalid/pack.json"
        return b"{}"

    monkeypatch.setattr(fetch_lol_assets,"read_web",read)
    bundle = fetch_lol_assets.Bundle("https://example.invalid/pack.json")
    with pytest.raises(ValueError,match="无效的资产路径"):
        bundle.read(entry)


def test_versioned_riot_public_data_address_is_printed_without_fetch(monkeypatch,capsys):
    monkeypatch.setattr(fetch_lol_assets,"read_web",lambda *_:pytest.fail("Metadata URL mode fetched data"))
    main(["--champion","ahri","--data-dragon-data","16.23.1","--locale","en_US"])
    assert capsys.readouterr().out.strip()=="https://ddragon.leagueoflegends.com/cdn/16.23.1/data/en_US/champion/Ahri.json"
    with pytest.raises(SystemExit):
        main(["--champion","ahri","--data-dragon-data","../16.23.1"])


@pytest.mark.parametrize("parser",[parse_skn,parse_skl,parse_anm,glb_json])
def test_truncated_file_is_rejected(parser):
    with pytest.raises(ValueError):
        parser(b"\0"*4)


def test_dds_dxt5():
    data = BytesIO()
    Image.new("RGBA",(4,4),(255,0,0,180)).save(data,format="DDS",pixel_format="DXT5")
    with Image.open(BytesIO(texture_png(data.getvalue()))) as image:
        assert image.getpixel((2,2)) == (255,0,0,180)


@pytest.mark.parametrize("flags",[0,2])
def test_skn_v4_material_indices(flags):
    base = mesh_file()
    vertices = base[22:]
    material = struct.pack("<64s4i",b"blade",3,3,0,3)
    header = struct.pack("<IHHI",0x112233,4,1,1)+material+struct.pack("<5I40x",flags,3,6,52,0)
    index = struct.pack("<3H",*(range(3) if flags else range(3,6)))
    got, ranges = parse_skn(header+index+vertices*2)
    assert len(got)==6 and ranges[0].name=="blade"
    assert ranges[0].indices.tolist()==[0,1,2]


def test_skl_legacy_global_matrices():
    identity = (1,0,0,0,0,1,0,0,0,0,1,0)
    up = (1,0,0,0,0,1,0,105,0,0,1,0)
    raw = struct.pack("<8s2I",b"r3d2sklt",2,2)
    raw += struct.pack("<32sif12f", b"root",-1,0,*identity)
    raw += struct.pack("<32sif12f", b"tip",0,0,*up)
    raw += struct.pack("<2I",1,1)
    joints, indices = parse_skl(raw)
    assert indices == [1]
    np.testing.assert_allclose(joints[1].position,[0,105,0])
    assert joints[1].inverse_bind[1,3] == -105
