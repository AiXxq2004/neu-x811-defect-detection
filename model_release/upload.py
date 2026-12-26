#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把两个发布权重 + 模型卡同步到魔搭 ModelScope / Hugging Face Hub。

用法（Git Bash 示例）:
  python model_release/upload.py --dry-run                 # 只准备暂存目录并核对哈希, 不联网
  export HF_TOKEN=hf_xxx                                   # https://huggingface.co/settings/tokens (write)
  python model_release/upload.py --target hf --owner AiXxq2004
  export MODELSCOPE_API_TOKEN=ms_xxx                       # https://modelscope.cn/my/myaccesstoken
  python model_release/upload.py --target modelscope --owner AiXxq2004
  python model_release/upload.py --target both --owner AiXxq2004

说明:
  - 仓库默认名 neu-x811-defect-detection; 可用 --repo-name / --hf-repo / --ms-repo 覆盖。
  - owner 也可分别用 --hf-owner / --ms-owner 指定; 魔搭不传 owner 时不会自动猜。
  - 令牌仅从环境变量或 --hf-token / --ms-token 读取, 不落盘; 不传时尝试复用本机登录态
    (hf auth login / modelscope 本地缓存)。
  - 暂存目录 model_release/_staging/<target>/ 里权重用硬链接(失败则复制), 上传成功后自动删除。
  - 目标仓库均为公开; 魔搭许可证设为 GPL-3.0, HF 读模型卡 front matter (gpl-3.0)。
"""
import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARD_DIR = Path(__file__).resolve().parent
STAGE_ROOT = CARD_DIR / "_staging"

REPO_NAME_DEFAULT = "neu-x811-defect-detection"
WEIGHTS = {
    "x416_ft_v2.pt": "e524fb4ebb5debd7308f09375eef887bc3fef56b2aeb11a7212184e7f8c7bfa2",
    "x416_ft_crazing.pt": "b02f17f176ce1c40b9445fb8c9fdc5e477b237334f95527131f10f09cda0bea4",
}
GITATTRIBUTES = "*.pt filter=lfs diff=lfs merge=lfs -text\n"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_front_matter(text: str):
    """拆出模型卡开头的 YAML front matter。返回 (front_with_delimiters, body)。"""
    if not text.startswith("---\n"):
        return "", text
    end = text.find("\n---\n", 4)
    if end < 0:
        return "", text
    return text[: end + 5], text[end + 5 :].lstrip("\n")


def link_or_copy(src: Path, dst: Path):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def prepare_stage(target: str) -> Path:
    """生成某个平台的上传目录: 2 个权重 + LICENSE + README.md + .gitattributes。"""
    dst = STAGE_ROOT / target
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)

    card = (CARD_DIR / "README.md").read_text(encoding="utf-8")
    front, body = split_front_matter(card)
    if target == "hf":
        text = card                                   # HF 用 YAML front matter 填 license/tags
    else:
        text = body                                   # 魔搭用纯 Markdown 模型卡
    (dst / "README.md").write_text(text, encoding="utf-8", newline="\n")

    for name, expected in WEIGHTS.items():
        src = ROOT / "weights" / "trained" / name
        if not src.exists():
            sys.exit(f"[错误] 缺少权重: {src}")
        actual = sha256(src)
        if actual != expected:
            sys.exit(f"[错误] {name} SHA256 不符\n  期望 {expected}\n  实际 {actual}")
        link_or_copy(src, dst / name)
        print(f"  + {name}  {src.stat().st_size / 1048576:.1f} MiB  sha256 OK")

    shutil.copy2(ROOT / "LICENSE", dst / "LICENSE")
    (dst / ".gitattributes").write_text(GITATTRIBUTES, encoding="utf-8", newline="\n")
    print(f"  暂存目录: {dst}")
    return dst


def env_token(*names):
    for n in names:
        v = os.environ.get(n)
        if v:
            return v.strip()
    return None


def upload_hf(repo_id: str, stage: Path, token, message: str):
    try:
        from huggingface_hub import HfApi
    except ImportError:
        sys.exit("缺少 huggingface_hub: pip install huggingface_hub")
    api = HfApi(token=token) if token else HfApi()
    me = api.whoami()
    print(f"HF 登录账号: {me.get('name')}")
    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
    commit = api.upload_folder(
        repo_id=repo_id, repo_type="model", folder_path=str(stage), commit_message=message
    )
    print(f"[HF] 完成: https://huggingface.co/{repo_id}  ({getattr(commit, 'commit_id', commit)})")


def upload_modelscope(repo_id: str, stage: Path, token, message: str):
    try:
        from modelscope.hub.api import HubApi
        from modelscope.hub.constants import Licenses, ModelVisibility
    except ImportError:
        sys.exit("缺少 modelscope: pip install 'modelscope>=1.40,<2'")
    api = HubApi(token=token) if token else HubApi()
    try:
        api.create_repo(
            repo_id,
            visibility=ModelVisibility.PUBLIC,
            repo_type="model",
            license=Licenses.GPL_V3,
            chinese_name="NEU-X811 钢材表面缺陷检测",
            exist_ok=True,
        )
    except Exception as e:  # 已存在/无权限等; 交给 upload_folder 给出最终错误
        print(f"[警告] 魔搭创建/检查仓库返回: {e}")
    api.upload_folder(repo_id=repo_id, folder_path=str(stage), repo_type="model", commit_message=message)
    print(f"[ModelScope] 完成: https://modelscope.cn/models/{repo_id}")


def resolve_repo_id(target: str, args, token) -> str:
    if target == "hf":
        if args.hf_repo:
            return args.hf_repo
        owner = args.hf_owner or args.owner
        if not owner:
            try:
                from huggingface_hub import HfApi
                owner = (HfApi(token=token) if token else HfApi()).whoami().get("name")
            except Exception as e:
                sys.exit(f"无法自动获取 Hugging Face 用户名，请传 --hf-owner 或先 `hf auth login`。原因: {e}")
        return f"{owner}/{args.repo_name}"
    if args.ms_repo:
        return args.ms_repo
    owner = args.ms_owner or args.owner
    if not owner:
        sys.exit("魔搭请用 --owner 或 --ms-owner 指定昵称（例如 --owner AiXxq2004），或直接 --ms-repo 昵称/仓库名")
    return f"{owner}/{args.repo_name}"


def main():
    ap = argparse.ArgumentParser(description="同步 NEU-X811 权重与模型卡到 ModelScope / Hugging Face")
    ap.add_argument("--target", choices=["hf", "modelscope", "both"], default="both")
    ap.add_argument("--owner", default=None, help="两个平台同名时共用的账号名")
    ap.add_argument("--hf-owner", default=None)
    ap.add_argument("--ms-owner", default=None)
    ap.add_argument("--repo-name", default=REPO_NAME_DEFAULT)
    ap.add_argument("--hf-repo", default=None, help="完整 repo id，如 user/name")
    ap.add_argument("--ms-repo", default=None, help="完整 repo id，如 昵称/name")
    ap.add_argument("--hf-token", default=None, help="默认读环境变量 HF_TOKEN / HUGGING_FACE_HUB_TOKEN")
    ap.add_argument("--ms-token", default=None, help="默认读环境变量 MODELSCOPE_API_TOKEN / MODELSCOPE_SDK_TOKEN")
    ap.add_argument("--message", default="Add NEU-X811 steel surface defect detection weights and model card")
    ap.add_argument("--dry-run", action="store_true", help="只生成暂存目录并核对哈希，不上传")
    ap.add_argument("--keep-stage", action="store_true", help="上传成功后保留暂存目录")
    args = ap.parse_args()

    targets = ["hf", "modelscope"] if args.target == "both" else [args.target]
    hf_token = args.hf_token or env_token("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
    ms_token = args.ms_token or env_token("MODELSCOPE_API_TOKEN", "MODELSCOPE_SDK_TOKEN")

    print(f"发布权重 -> {', '.join(targets)} | 仓库名: {args.repo_name}")
    for t in targets:
        token = hf_token if t == "hf" else ms_token
        label = "HF" if t == "hf" else "ModelScope"
        print(f"\n== [{label}] 准备暂存目录 ==")
        stage = prepare_stage(t)
        repo_id = resolve_repo_id(t, args, token)
        print(f"  目标仓库: {repo_id}")
        if args.dry_run:
            print(f"  [dry-run] 不上传（将上传 {len(list(stage.iterdir()))} 个文件）")
            continue
        if not token and not args.dry_run:
            hint = "hf auth login" if t == "hf" else "export MODELSCOPE_API_TOKEN=..."
            print(f"  [提示] 未检测到 {label} 令牌环境变量，尝试使用本机登录态；失败请先 {hint}")
        if t == "hf":
            upload_hf(repo_id, stage, token, args.message)
        else:
            upload_modelscope(repo_id, stage, token, args.message)
        if not args.keep_stage:
            shutil.rmtree(stage, ignore_errors=True)
            print("  暂存目录已清理")

    if args.dry_run:
        print("\n[dry-run] 完成；正式上传请去掉 --dry-run 并提供令牌。")
    else:
        print("\n全部完成。建议回到 README 补充 ModelScope / Hugging Face 下载链接。")


if __name__ == "__main__":
    main()
