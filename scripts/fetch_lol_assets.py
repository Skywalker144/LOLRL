#!/usr/bin/env python3
"""Package authorized champion assets for offline use."""
from argparse import ArgumentParser
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urljoin, urlsplit
from urllib.request import urlopen

try:
    from .lol_asset_formats import build_glb, glb_json, parse_skn, require, texture_png
except ImportError:
    from lol_asset_formats import build_glb, glb_json, parse_skn, require, texture_png

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT/"web"/"local_assets"/"champions"
ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
FILE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}")
ICON_KEYS = {"portrait","p","q","q1","q2","q3","w","e","e2","r","r2","f",
             "hammer_q","hammer_w","hammer_e","hammer_r",
             "qq","qw","qe","wq","ww","we","eq","ew","ee","wash"}
ICON_EXTENSIONS = ("png","webp","jpg","jpeg")
DATA_DRAGON_IDS = {name.lower():name for name in ("Aatrox","Ahri","Camille","Darius","Jayce","Renekton")}
CLIPS = {
    "idle":["idle1","idle2"], "run":["run1","move","walk"],
    "attack_1":["attack1","basicattack","attack"], "attack_2":["attack2","basicattack2"],
    "attack_passive":["crit","critattack","passiveattack"],
    **{f"q{i}":[f"spell1{letter}",f"q{i}cast",f"spell1_{i}"]
       for i,letter in enumerate("abc",1)},
    "w":["spell2","wcast"], "e":["spell3","dash"], "r_cast":["spell4","rcast"],
    "airborne":["knockup","knockback"], "death":["death1","death2"],
}
MAX_FILE_SIZE = 128*1024*1024


def read_web(url):
    with urlopen(url,timeout=20) as response:
        payload = response.read(MAX_FILE_SIZE+1)
    require(len(payload)<=MAX_FILE_SIZE, f"下载文件过大 {url}")
    return payload


class Bundle:
    def __init__(self, source=None):
        self.remote = False
        self.base = None
        if source is None:
            self.doc = {}
            return
        source = str(source)
        parsed = urlsplit(source)
        self.remote = bool(parsed.scheme or parsed.netloc)
        if self.remote:
            require(parsed.scheme in ("http","https") and parsed.hostname and parsed.username is None
                    and parsed.password is None and not parsed.fragment and not any(char.isspace() for char in source),
                    "资产清单 URL 需要合法的 HTTP(S) 地址，且不能包含登录信息或片段")
            port = parsed.port
            require(port is None or port > 0, "无效的资产清单 URL 端口")
            self.base = source
            raw = read_web(source)
        else:
            path = Path(source).resolve()
            self.base = path.parent
            raw = path.read_bytes()
        self.doc = json.loads(raw)
        require(isinstance(self.doc,dict), "资产源清单需要是 JSON 对象")

    @classmethod
    def from_directory(cls, root, champion):
        base = root.resolve()
        folder = base if root.name == champion else (base/champion).resolve()
        require(folder.is_relative_to(base) and folder.is_dir(), f"找不到英雄资产目录 {base/champion}")
        manifest = next((folder/name for name in ("source.json","manifest.json") if (folder/name).is_file()), None)
        if manifest is not None:
            require(manifest.resolve().is_relative_to(folder), f"资产源清单超出英雄目录 {manifest}")
        bundle = cls(manifest)
        bundle.base = folder
        if (folder/"model.glb").is_file() and not any(bundle.doc.get(key) for key in ("model","skn","skl")):
            bundle.doc["model"] = "model.glb"
        icons = bundle.doc.setdefault("icons",{})
        require(isinstance(icons,dict), "图标清单需要是 JSON 对象")
        for key in sorted(ICON_KEYS-icons.keys()):
            filename = next((f"{key}.{ext}" for ext in ICON_EXTENSIONS if (folder/f"{key}.{ext}").is_file()), None)
            if filename is not None:
                icons[key] = filename
        require(manifest is not None or bundle.doc.get("model") or icons, f"英雄资产目录为空 {folder}")
        return bundle

    def read(self, entry):
        require(isinstance(entry,str) and self.base is not None, "缺少资产源路径")
        relative = Path(entry)
        require(not relative.is_absolute() and all(FILE.fullmatch(part) for part in relative.parts)
                and bool(relative.parts), f"无效的资产路径 {entry}")
        if self.remote:
            return read_web(urljoin(self.base,relative.as_posix()))
        path = (self.base/relative).resolve()
        require(path.is_relative_to(self.base), f"资产路径超出源目录 {entry}")
        return path.read_bytes()


def clip_map(doc, explicit):
    names = [clip["name"] for clip in doc.get("animations",[]) if clip.get("name")]
    by_key = {re.sub(r"[^a-z0-9]", "", name.lower()): name for name in names}
    result = {}
    for state,alts in CLIPS.items():
        options = [state,*alts]
        for option in options:
            key = re.sub(r"[^a-z0-9]", "", option)
            match = by_key.get(key)
            if not match and len(key)>2:
                match = next((name for k,name in by_key.items() if k.endswith(key)),None)
            if match:
                result[state] = match
                break
    for key,name in explicit.items():
        require(name in names, f"清单为 {key} 指定了不存在的动画 {name}")
        result[key] = name
    return result


def external_glb(exe, skn, skl, animations, textures, stage):
    model = stage/"output.glb"
    mesh, rig = stage/"model.skn", stage/"model.skl"
    mesh.write_bytes(skn)
    rig.write_bytes(skl)
    command = [exe,"skn2gltf","-m",str(mesh),"-s",str(rig),"-g",str(model)]
    if animations:
        folder = stage/"animations"
        folder.mkdir()
        for name,data in animations.items():
            (folder/(name+".anm")).write_bytes(data)
        command += ["-a",str(folder)]
    materials, paths = [], []
    for i,submesh in enumerate(parse_skn(skn)[1]):
        texture = textures.get(submesh.name.lower(),textures.get("*"))
        if texture:
            path = stage/f"mat_{i}.png"
            path.write_bytes(texture)
            materials.append(submesh.name)
            paths.append(str(path))
    if paths:
        command += ["--materials",*materials,"--textures",*paths]
    subprocess.run(command,check=True, capture_output=True,timeout=120)
    return model.read_bytes()


def model_from(bundle, args, stage):
    doc = bundle.doc
    if args.import_glb:
        return args.import_glb.read_bytes(), "imported"
    if doc.get("model"):
        return bundle.read(doc["model"]), "bundle"
    if not (doc.get("skn") or doc.get("skl")):
        return None, "procedural"
    require(doc.get("skn") and doc.get("skl"), "转换模型需要同时提供 SKN 和 SKL")
    skn, skl = bundle.read(doc["skn"]), bundle.read(doc["skl"])
    def read_clips(entries):
        for name,path in entries.items():
            require(FILE.fullmatch(name), f"无效的动画名称 {name}")
            yield name,bundle.read(path)
    animations = dict(read_clips(doc.get("clips",{})))
    textures = {name.lower():texture_png(bundle.read(path)) for name,path in doc.get("textures",{}).items()}
    external = shutil.which("lol2gltf")
    if external and not args.python_only:
        try:
            model = external_glb(external,skn,skl,animations,textures,stage)
            glb_json(model)
            return model, "lol2gltf"
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            print(f"lol2gltf 转换失败，改用 Python。{error}", file=sys.stderr)
    return build_glb(skn,skl,animations,textures), "python"


def calibration(raw):
    transform = dict(raw)
    transform.setdefault("yaw",0)
    for field in ("scale","yaw"):
        if field in transform:
            require(isinstance(transform[field], (int,float)) and math.isfinite(transform[field]),
                    f"无效的模型校准参数 {field}")
    require(transform.get("scale",1)>0, "模型缩放必须为正")
    if "offset" in transform:
        offset = transform["offset"]
        require(isinstance(offset,list) and len(offset)==3
                and all(isinstance(v,(int,float)) and math.isfinite(v) for v in offset), "无效的模型偏移")
    return transform


def package(args):
    require(ID.fullmatch(args.champion), "英雄 ID 需使用小写字母、数字、连字符或下划线")
    require(FILE.fullmatch(args.patch) and FILE.fullmatch(args.skin), "无效的版本或皮肤 ID")
    source = args.source
    if source:
        source = source.replace("{champion}",args.champion).replace("{patch}",args.patch).replace("{skin}",args.skin)
    bundle = Bundle.from_directory(args.asset_root,args.champion) if args.asset_root else Bundle(source)
    require(bundle.doc.get("champion",args.champion)==args.champion, "清单英雄 ID 与 --champion 不符")
    out = args.out/args.champion
    args.out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".asset-build-",dir=args.out) as folder:
        stage = Path(folder)
        model, converter = model_from(bundle,args,stage)
        if model is None and (out/"model.glb").is_file():
            model, converter = (out/"model.glb").read_bytes(), "existing"
        doc = glb_json(model) if model else {}
        explicit = bundle.doc.get("animations",{})
        icons = {}
        for key,path in bundle.doc.get("icons",{}).items():
            require(key in ICON_KEYS, f"未知图标类型 {key}")
            icons[key] = f"{key}.png"
            (stage/icons[key]).write_bytes(texture_png(bundle.read(path)))
        manifest = dict(version=1,champion=args.champion,patch=args.patch,skin=args.skin,
                        model="model.glb" if model else None, source=converter,icons=icons,
                        transform=calibration(bundle.doc.get("transform",{})),animations=clip_map(doc,explicit))
        (stage/"manifest.json").write_text(json.dumps(manifest, indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
        if model:
            (stage/"model.glb").write_bytes(model)
        out.mkdir(exist_ok=True)
        for name in [*icons.values(), *(["model.glb"] if model else []), "manifest.json"]:
            (stage/name).replace(out/name)
    return out/"manifest.json"


def data_dragon_url(champion, version, locale):
    name = DATA_DRAGON_IDS.get(champion)
    require(name is not None, "Data Dragon 查阅模式支持本项目的六位英雄")
    require(re.fullmatch(r"\d+\.\d+\.\d+",version,re.ASCII), "Data Dragon 版本需要为 16.23.1 这类完整版本号")
    require(re.fullmatch(r"[a-z]{2}_[A-Z]{2}",locale), "Data Dragon 语言代码需要为 zh_CN 这类形式")
    return f"https://ddragon.leagueoflegends.com/cdn/{version}/data/{locale}/champion/{name}.json"


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--champion", required=True)
    parser.add_argument("--skin",default="base")
    parser.add_argument("--patch",default="latest")
    parser.add_argument("--out",type=Path,default=ASSETS)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--source", help="授权来源清单路径或 HTTP(S) URL，可含 {champion}、{skin}、{patch}")
    source.add_argument("--asset-root",type=Path,help="授权资产根目录，或直接指定以英雄 ID 命名的目录")
    parser.add_argument("--import-glb",type=Path,help="导入已准备好的内嵌式 GLB，可搭配清单安装图标")
    parser.add_argument("--procedural",action="store_true",help="无需输入资产，生成默认兜底清单")
    parser.add_argument("--data-dragon-data",metavar="VERSION",help="显示指定 Riot Data Dragon 版本的英雄静态数据地址")
    parser.add_argument("--locale",default="zh_CN",help="Data Dragon 查询语言，默认 zh_CN")
    parser.add_argument("--python-only",action="store_true")
    args = parser.parse_args(argv)
    has_assets = any((args.source,args.asset_root,args.import_glb))
    if sum((has_assets,args.procedural,bool(args.data_dragon_data))) != 1:
        parser.error("请选择 --source、--asset-root、--import-glb、--procedural 或 --data-dragon-data")
    try:
        if args.data_dragon_data:
            print(data_dragon_url(args.champion,args.data_dragon_data,args.locale))
        else:
            print(package(args))
    except (KeyError,TypeError,ValueError,OSError) as error:
        parser.exit(1,f"{error}\n")


if __name__=="__main__":
    main()
