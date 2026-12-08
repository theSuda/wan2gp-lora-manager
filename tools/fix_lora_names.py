"""One-time fix for LoRAs saved under generic names such as Lora.safetensors.

Older versions of the LoRA Manager saved some CivitAI downloads as "Lora.safetensors", and each new
download replaced the previous one. This script finds the files that are left, identifies each one
on CivitAI by its SHA256 hash, and renames it to its real name. Its .lset file and LoRA Manager
metadata are moved with it.

Files that were overwritten are gone; download them again from the CivitAI Browser.

Usage (close WanGP first):
    python fix_lora_names.py "C:\\path\\to\\Wan2GP"            preview only, changes nothing
    python fix_lora_names.py "C:\\path\\to\\Wan2GP" --apply    rename the files
Options:
    --api-key KEY   CivitAI API key, needed only to look up some NSFW / restricted models
"""
import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request

GENERIC_FILE_STEMS = {"lora", "model", "lora_model", "lora_weights", "pytorch_lora_weights", "adapter_model",
                      "diffusion_pytorch_model", "output", "last", "final", "checkpoint", "weights", "untitled"}
LORA_EXTS = (".safetensors", ".sft")
BY_HASH_URL = "https://civitai.com/api/v1/model-versions/by-hash/{}"


def sanitize_filename(name):
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '', str(name or ''))
    name = re.sub(r'\s+', '_', name).strip(' ._')
    return name[:150]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def lookup(file_hash, api_key):
    headers = {"User-Agent": "wan2gp-lora-manager/fix_lora_names"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(BY_HASH_URL.format(file_hash), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r), None
    except urllib.error.HTTPError as e:
        return None, "not found on CivitAI" if e.code == 404 else f"HTTP {e.code}"
    except Exception as e:
        return None, str(e)


def build_name(data, file_hash, ext):
    """Same rule as the plugin: the API's file name, or <model>_<version> when that name is generic."""
    files = data.get("files", [])
    match = next((f for f in files if (f.get("hashes", {}).get("SHA256") or "").lower() == file_hash), None)
    api_stem = os.path.splitext(sanitize_filename((match or {}).get("name", "")))[0]
    if api_stem and api_stem.lower() not in GENERIC_FILE_STEMS:
        return api_stem + ext
    parts = [(data.get("model") or {}).get("name", ""), data.get("name", "")]
    stem = sanitize_filename("_".join(p for p in parts if p)) or f"civitai_{data.get('modelId', 'lora')}"
    return stem + ext


def unique_path(folder, fname, taken):
    stem, ext = os.path.splitext(fname)
    path, n = os.path.join(folder, fname), 1
    while os.path.exists(path) or os.path.normcase(path) in taken:
        path = os.path.join(folder, f"{stem}_{n}{ext}")
        n += 1
    taken.add(os.path.normcase(path))
    return path


def metadata_path(wangp, loras_root, lora_path):
    rel = os.path.relpath(lora_path, loras_root)
    return os.path.join(wangp, "loras_metadata", os.path.dirname(rel), os.path.splitext(os.path.basename(rel))[0] + ".json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wangp_dir", help="WanGP folder (the one containing 'loras')")
    ap.add_argument("--apply", action="store_true", help="rename files (default: preview only)")
    ap.add_argument("--api-key", default="", help="CivitAI API key")
    args = ap.parse_args()

    wangp = os.path.abspath(args.wangp_dir)
    loras_root = os.path.join(wangp, "loras")
    if not os.path.isdir(loras_root):
        sys.exit(f"No 'loras' folder in {wangp}")

    targets = []
    for root, dirs, files in os.walk(loras_root):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for f in files:
            stem, ext = os.path.splitext(f)
            if ext.lower() in LORA_EXTS and stem.lower() in GENERIC_FILE_STEMS:
                targets.append(os.path.join(root, f))

    if not targets:
        print("No LoRAs with generic names found. Nothing to fix.")
        return

    print(f"{'Renaming' if args.apply else 'Preview -'} {len(targets)} file(s) with generic names:\n")
    taken, renamed, skipped = set(), 0, 0
    for path in targets:
        rel = os.path.relpath(path, loras_root)
        print(f"{rel}")
        file_hash = sha256(path)
        data, err = lookup(file_hash, args.api_key)
        if err:
            print(f"    skipped: {err}\n")
            skipped += 1
            continue

        folder, ext = os.path.dirname(path), os.path.splitext(path)[1]
        new_path = unique_path(folder, build_name(data, file_hash, ext), taken)
        title = f"{(data.get('model') or {}).get('name', '?')} / {data.get('name', '?')}"
        print(f"    CivitAI: {title}")
        print(f"    -> {os.path.relpath(new_path, loras_root)}")

        if args.apply:
            try:
                os.rename(path, new_path)
            except OSError as e:
                print(f"    skipped: could not rename ({e}). Is WanGP still running?\n")
                skipped += 1
                continue

            # .lset next to the LoRA: move it and point its 'loras' list at the new file name.
            old_lset, new_lset = os.path.splitext(path)[0] + ".lset", os.path.splitext(new_path)[0] + ".lset"
            if os.path.exists(old_lset):
                try:
                    with open(old_lset, encoding="utf-8") as f:
                        lset = json.load(f)
                    old_name, new_name = os.path.basename(path), os.path.basename(new_path)
                    lset["loras"] = [new_name if l == old_name else l for l in lset.get("loras", [])]
                    with open(new_lset, "w", encoding="utf-8") as f:
                        json.dump(lset, f, indent=4)
                    os.remove(old_lset)
                except Exception as e:
                    print(f"    warning: .lset not moved ({e})")

            # LoRA Manager metadata: write fresh data for this exact file, drop the old (possibly stale) one.
            old_meta, new_meta = metadata_path(wangp, loras_root, path), metadata_path(wangp, loras_root, new_path)
            try:
                os.makedirs(os.path.dirname(new_meta), exist_ok=True)
                with open(new_meta, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=4)
                if os.path.exists(old_meta):
                    os.remove(old_meta)
            except Exception as e:
                print(f"    warning: metadata not updated ({e})")
            renamed += 1
        print()

    if args.apply:
        print(f"Done: {renamed} renamed, {skipped} skipped.")
        if renamed:
            print("Saved WanGP settings or presets that used the old name need that LoRA picked again.")
    else:
        print(f"{len(targets) - skipped} file(s) can be renamed, {skipped} skipped. Run again with --apply to rename.")


if __name__ == "__main__":
    main()
