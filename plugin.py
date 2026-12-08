import gradio as gr
import os
import json
import hashlib
import requests
import time
import shutil
import tempfile
import cv2
import base64
import re
import traceback
import html as html_lib
from urllib.parse import urlparse, parse_qs
import functools
import inspect
from shared.utils.plugins import WAN2GPPlugin

# Verbose terminal logging, off by default. Set env var LORA_MANAGER_DEBUG=1 to enable.
DEBUG = os.environ.get("LORA_MANAGER_DEBUG", "0") == "1"

def log(msg):
    """Debug print that can never raise (e.g. on consoles that can't encode some characters)."""
    if not DEBUG: return
    try:
        print(f"[LoRA Manager] {msg}", flush=True)
    except Exception:
        try: print(f"[LoRA Manager] {msg}".encode("ascii", "replace").decode("ascii"), flush=True)
        except Exception: pass

def _short(v, n=80):
    s = repr(v)
    return s if len(s) <= n else s[:n] + "..."

def _logged(fn):
    """Log entry, exit time and full traceback of any error for a plugin method."""
    try: param_names = list(inspect.signature(fn).parameters)[1:]
    except (TypeError, ValueError): param_names = []
    secret = {"key", "api_key"}

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        shown = []
        for i, a in enumerate(args[1:]):
            name = param_names[i] if i < len(param_names) else ""
            if name in secret: shown.append(f"{name}=<{'set' if a else 'empty'}>")
            elif not isinstance(a, (dict, list)) or len(repr(a)) < 120: shown.append(_short(a))
        args_txt = ", ".join(shown)
        log(f"-> {fn.__name__}({args_txt})")
        t0 = time.time()
        try:
            result = fn(*args, **kwargs)
        except Exception:
            log(f"!! {fn.__name__} FAILED after {time.time() - t0:.2f}s:")
            traceback.print_exc()
            raise
        log(f"<- {fn.__name__} done in {time.time() - t0:.2f}s")
        return result
    return wrapper

log(f"plugin module imported (gradio {getattr(gr, '__version__', '?')}, file {os.path.abspath(__file__)})")

CIVITAI_HOST = "https://civitai.com"      # SFW site (PG / PG-13); also used for API calls
CIVITAI_NSFW_HOST = "https://civitai.red"  # NSFW site (R and above), same URL paths
# nsfwLevel is a bitmask: 1=PG, 2=PG-13, 4=R, 8=X, 16=XXX, 32=Blocked. Anything from R up is NSFW.
NSFW_LEVEL_BITS = 4 | 8 | 16 | 32
REST_URL = "https://civitai.com/api/v1/models"
ENUMS_URL = "https://civitai.com/api/v1/enums"
IMAGE_BASE_URL = "https://imagecache.civitai.com/xG1nkqKTMzGDvpLrqFT7WA"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"

# "Relevance" = let CivitAI rank text-search results by match quality (no sort param sent).
SORT_OPTIONS = ["Relevance", "Highest Rated", "Most Downloaded", "Most Liked", "Most Collected", "Most Discussed", "Newest"]
PERIOD_OPTIONS = ["AllTime", "Year", "Month", "Week", "Day"]
PAGE_SIZE_OPTIONS = [20, 40, 60, 100]
THUMB_WIDTH = 450

# Fallback lists, only used if CivitAI's /enums endpoint can't be reached and no cached copy exists.
# Names must match CivitAI's /api/v1/enums spelling exactly (last synced Nov 2026).
FALLBACK_MODEL_TYPES = [
    "Checkpoint", "LORA", "LoCon", "DoRA", "TextualInversion", "Hypernetwork",
    "AestheticGradient", "Controlnet", "Upscaler", "MotionModule", "VAE",
    "TextEncoder", "UNet", "CLIPVision", "Poses", "Wildcards", "Workflows",
    "ComfyWorkflows", "Detection", "Other"
]
FALLBACK_BASE_MODELS = [
    # Video
    "Wan Video 1.3B t2v", "Wan Video 14B t2v", "Wan Video 14B i2v 480p", "Wan Video 14B i2v 720p",
    "Wan Video 2.2 TI2V-5B", "Wan Video 2.2 I2V-A14B", "Wan Video 2.2 T2V-A14B",
    "Wan Video 2.5 T2V", "Wan Video 2.5 I2V", "Wan Video 2.7", "Wan Video 3.0",
    "Hunyuan Video", "LTXV", "LTXV2", "LTXV 2.3", "LTXV 2.5", "Flux 3 Video", "CogVideoX", "Mochi",
    # Image
    "Flux.1 D", "Flux.1 S", "Flux.1 Krea", "Flux.1 Kontext", "Flux.2 D",
    "Flux.2 Klein 9B", "Flux.2 Klein 4B", "Flux.3", "Flux.3 Klein",
    "Qwen", "Qwen 2", "Qwen 2.1", "Qwen 3", "ZImageTurbo", "ZImageBase", "Wan Image 2.7",
    "Chroma", "HiDream", "Hunyuan 1", "Illustrious", "NoobAI", "Pony", "Pony V7",
    "SDXL 1.0", "SD 1.5",
    "Other"
]
DEFAULT_BASE_SELECTION = []

CIVIT_TO_WANGP_ARCH = {
    "Wan Video 14B t2v": "t2v",
    "Wan Video 1.3B t2v": "t2v_1.3B",
    "Wan Video 14B i2v 480p": "i2v",
    "Wan Video 14B i2v 720p": "i2v",
    "Wan Video 2.2 T2V-A14B": "t2v",
    "Wan Video 2.2 I2V-A14B": "t2v",
    "Wan Video 2.2 TI2V-5B": "ti2v_2_2",
    "Hunyuan Video": "hunyuan_1_5_t2v",
    "Hunyuan 1": "hunyuan",
    "Flux.1 D": "flux",
    "Flux.1 S": "flux_schnell",
    "Flux.1 Krea": "flux",
    "Flux.1 Kontext": "flux_dev_kontext",
    "Flux.2 D": "flux2_dev",
    "LTXV": "ltxv_13B",
    "Qwen": "qwen_image_20B",
    "ZImageTurbo": "z_image",
    "Mochi": "mocha"
}

PLACEHOLDER_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 24 24" fill="none" stroke="#4b5563" stroke-width="1" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect><circle cx="8.5" cy="8.5" r="1.5"></circle><polyline points="21 15 16 10 5 21"></polyline></svg>"""
PLACEHOLDER_B64 = f"data:image/svg+xml;base64,{base64.b64encode(PLACEHOLDER_SVG.encode('utf-8')).decode('utf-8')}"

class LoraManagerPlugin(WAN2GPPlugin):
    def __init__(self):
        super().__init__()      
        self.plugin_dir = os.path.dirname(os.path.abspath(__file__))
        self.lora_root = "loras" 
        self.finetunes_root = "finetunes"
        self.metadata_root = "loras_metadata"
        
        self.settings_path = os.path.join(self.plugin_dir, "settings.json")
        
        self.previews_dir = os.path.abspath(os.path.join("icons", "lora_previews"))
        os.makedirs(self.previews_dir, exist_ok=True)
        os.makedirs(self.metadata_root, exist_ok=True)
        
        if not os.path.exists(self.finetunes_root):
            try: os.makedirs(self.finetunes_root, exist_ok=True)
            except: pass

        self.saved_settings = {}
        self.civit_base_models = list(FALLBACK_BASE_MODELS)
        self.civit_model_types = list(FALLBACK_MODEL_TYPES)
        self.enums_source = "built-in list"
        self.manager_to_browser_btn = None
        self.manager_to_browser_state = None
        self.civit_tabs = None
        self.api_key = None
        self.loras_multipliers = None  # filled in by WanGP if the generator exposes it
        log(f"plugin instance created (cwd={os.getcwd()}, plugin_dir={self.plugin_dir})")

    def setup_ui(self):
        self.request_global("get_lora_dir")
        self.request_global("get_state_model_type")
        self.request_global("model_types")
        self.request_global("get_model_name")

        self.request_component("state")
        self.request_component("prompt")
        self.request_component("loras_choices")
        self.request_component("loras_multipliers")
        self.request_component("main_tabs")
        log("requested globals: get_lora_dir, get_state_model_type, model_types, get_model_name; components: state, prompt, loras_choices, main_tabs")

        self.load_settings()
        log(f"settings loaded from {self.settings_path} (keys: {sorted(k for k in self.saved_settings if k != 'api_key')}, api_key set: {bool(self.saved_settings.get('api_key'))})")
        self.load_civitai_enums()

        self.on_tab_outputs = []

        # WanGP joins every plugin's JS with plain newlines, so this snippet starts with ';' and is
        # wrapped in its own function: neighbouring plugins' code can't run into it, or it into them.
        self.add_custom_js("""
          ;(function () {
            window.civitSelectCard = function(id) {
                const container = document.getElementById('civit_bridge_input');
                if (!container) return;
                const textarea = container.querySelector('textarea, input');
                if (!textarea) return;
                textarea.value = id;
                textarea.dispatchEvent(new Event('input', { bubbles: true }));
            };

            window.triggerManagerToBrowser = function() {
                const btn = document.getElementById('manager_to_browser_btn');
                if (btn) btn.click();
            };

            // Library grid: single selection. Sends the LoRA's path (relative to the loras root) to Python.
            window.selectLoraCard = function(el, relpath) {
                const grid = el.closest('.lora-grid');
                if (grid) grid.querySelectorAll('.lora-item.selected').forEach(x => x.classList.remove('selected'));
                el.classList.add('selected');
                const bridge = document.getElementById('lora_selection_bridge');
                if (!bridge) return console.error('[LoRA Manager] selection bridge not found');
                const textarea = bridge.querySelector('textarea, input');
                if (!textarea || textarea.value === relpath) return;
                textarea.value = relpath;
                textarea.dispatchEvent(new Event('input', { bubbles: true }));
            };

            // Clipboard copy with a fallback for plain-http pages (e.g. remote IP), where navigator.clipboard is unavailable.
            window.loraManagerCopy = function(text) {
                text = text || "";
                const fallback = () => {
                    const ta = document.createElement('textarea');
                    ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
                    document.body.appendChild(ta); ta.select();
                    try { document.execCommand('copy'); } catch (e) { console.error('[LoRA Manager] copy failed', e); }
                    document.body.removeChild(ta);
                };
                if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(text).catch(fallback);
                else fallback();
            };
          })();
        """)
        log("custom JS registered")

        self.add_tab(
            tab_id="lora_manager_tab",
            label="LoRA Manager",
            component_constructor=self.create_manager_ui,
            position=2
        )

        self.add_tab(
            tab_id="civitai_browser_tab",
            label="CivitAI Browser",
            component_constructor=self.create_browser_ui,
            position=3
        )
        log("tabs registered: 'LoRA Manager', 'CivitAI Browser' - setup_ui complete")

    def load_settings(self):
        if os.path.exists(self.settings_path):
            try:
                with open(self.settings_path, 'r', encoding='utf-8') as f:
                    self.saved_settings = json.load(f)
            except:
                self.saved_settings = {}
        else:
            self.saved_settings = {}

    def save_settings_to_disk(self, **kwargs):
        for k, v in kwargs.items():
            self.saved_settings[k] = v
        try:
            with open(self.settings_path, 'w', encoding='utf-8') as f:
                json.dump(self.saved_settings, f, indent=4)
        except Exception as e: print(f"Error saving settings: {e}")

    def load_civitai_enums(self):
        """Pull the base model / model type lists from CivitAI once per WanGP start.
        Falls back to the last successful copy on disk, then to the built-in lists."""
        cache_path = os.path.join(self.plugin_dir, "civitai_enums_cache.json")
        data, source = None, None
        try:
            r = requests.get(ENUMS_URL, headers=self.get_headers(), timeout=10)
            r.raise_for_status()
            data = r.json()
            source = "CivitAI (live)"
            try:
                with open(cache_path, 'w', encoding='utf-8') as f: json.dump(data, f, indent=2)
            except Exception as e: print(f"[LoRA Manager] Could not cache CivitAI enums: {e}")
        except Exception as e:
            print(f"[LoRA Manager] Could not fetch CivitAI base models ({e}); using cached list.")
            try:
                with open(cache_path, 'r', encoding='utf-8') as f: data = json.load(f)
                source = "cached copy"
            except Exception:
                data = None

        def clean(values):
            if not isinstance(values, list): return []
            out = list(dict.fromkeys(v for v in values if isinstance(v, str) and v.strip()))
            return sorted(out, key=str.lower)

        data = data if isinstance(data, dict) else {}
        # ActiveBaseModel = what CivitAI's own filter UI offers; BaseModel also includes deprecated ones.
        bases = clean(data.get("ActiveBaseModel")) or clean(data.get("BaseModel"))
        types = data.get("ModelType") if isinstance(data.get("ModelType"), list) else []
        types = [t for t in types if isinstance(t, str) and t.strip()]
        if bases and types:
            self.civit_base_models, self.civit_model_types = bases, types
            self.enums_source = source
        print(f"[LoRA Manager] {len(self.civit_base_models)} CivitAI base models loaded from {self.enums_source}.")

    def get_headers(self, api_key: str = "") -> dict:
        headers = {
            "User-Agent": USER_AGENT,
            "Content-Type": "application/json",
            "Referer": "https://civitai.com/models"
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def construct_media_url(self, uuid: str, width: int = 450, is_video: bool = False) -> str:
        filename = "preview.mp4" if is_video else "preview.jpg"
        return f"{IMAGE_BASE_URL}/{uuid}/width={width}/{filename}"

    def get_local_preview_path(self, model_id):
        if not model_id: return None, None
        for ext in ['.jpg', '.png', '.mp4', '.webm']:
            filename = f"{model_id}{ext}"
            local_path = os.path.join(self.previews_dir, filename)
            if os.path.exists(local_path):
                return local_path, f"/gradio_api/file={local_path}"
        return None, None

    def download_preview_image(self, url, model_id):
        if not url: return
        mode = self.saved_settings.get("preview_mode", "Image Thumbnail (First Frame)")
        
        try:
            is_video = url.endswith('.mp4') or url.endswith('.webm')
            ext = os.path.splitext(url)[1] if is_video else '.jpg'

            if is_video and mode == "Original Media (Video/Image)":
                target = os.path.join(self.previews_dir, f"{model_id}{ext}")
            else:
                target = os.path.join(self.previews_dir, f"{model_id}.jpg")

            r = requests.get(url, headers=self.get_headers(), stream=True)
            if r.status_code != 200: return

            if is_video:
                if mode == "Original Media (Video/Image)":
                    with open(target, 'wb') as f:
                        shutil.copyfileobj(r.raw, f)
                else:
                    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp_vid:
                        shutil.copyfileobj(r.raw, tmp_vid)
                        tmp_vid_path = tmp_vid.name
                    
                    try:
                        cap = cv2.VideoCapture(tmp_vid_path)
                        ret, frame = cap.read()
                        if ret: cv2.imwrite(target, frame)
                        cap.release()
                    except Exception as e: print(f"Frame extract error: {e}")
                    finally:
                        if os.path.exists(tmp_vid_path): os.remove(tmp_vid_path)
            else:
                with open(target, 'wb') as f:
                    shutil.copyfileobj(r.raw, f)
        except Exception as e: print(f"Preview download error: {e}")

    def generate_hash(self, file_path):
        hash_sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""): hash_sha256.update(chunk)
        return hash_sha256.hexdigest()

    def fetch_civitai_data_by_hash(self, file_path):
        try:
            file_hash = self.generate_hash(file_path)
            url = f"https://civitai.com/api/v1/model-versions/by-hash/{file_hash}"
            r = requests.get(url, headers=self.get_headers())
            if r.status_code != 200: return None, f"HTTP Error: {r.status_code}"
            data = r.json()
            if 'error' in data: return None, f"CivitAI Error: {data.get('error')}"
            return data, None
        except Exception as e: return None, str(e)

    def get_civitai_json_path(self, lora_full_path):
        rel_path = os.path.relpath(lora_full_path, self.lora_root)
        meta_dir = os.path.join(self.metadata_root, os.path.dirname(rel_path))
        if not os.path.exists(meta_dir): os.makedirs(meta_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(rel_path))[0]
        return os.path.join(meta_dir, base_name + ".json")

    def get_lset_path(self, lora_full_path):
        return os.path.splitext(lora_full_path)[0] + ".lset"

    def read_lset_data(self, lora_full_path):
        lset_path = self.get_lset_path(lora_full_path)
        if os.path.exists(lset_path):
            try:
                with open(lset_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except: pass
        return {}

    def read_lset_prompt_string(self, lora_full_path):
        data = self.read_lset_data(lora_full_path)
        raw = data.get("prompt", "")
        if isinstance(raw, list): return ", ".join(raw)
        return str(raw).strip()

    def write_lset(self, lora_full_path, prompt, loras_mult=None):
        lset_path = self.get_lset_path(lora_full_path)
        filename = os.path.basename(lora_full_path)

        existing = self.read_lset_data(lora_full_path)
        lora_list = existing.get("loras", [filename])
        if loras_mult is None: loras_mult = existing.get("loras_mult", "")

        # Same layout as WanGP's own LoRA presets (WanGP reads "loras_mult" when the preset is picked).
        data = {
            "loras": lora_list,
            "loras_mult": loras_mult,
            "prompt": prompt
        }
        
        try:
            with open(lset_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=4)
            return True
        except Exception as e:
            print(f"Error writing lset: {e}")
            return False

    def _fetch_and_process_single_lora(self, full_path, key=None):
        data, err = self.fetch_civitai_data_by_hash(full_path)
        if err: return False, err

        dest = self.get_civitai_json_path(full_path)
        try:
            with open(dest, 'w', encoding='utf-8') as f: json.dump(data, f, indent=4)
        except Exception as e: return False, f"JSON save failed: {e}"

        mid = data.get('modelId')
        img_url = None
        if 'images' in data and data['images']:
            img_url = data['images'][0].get('url')
        elif mid:
             try:
                 r = requests.get(f"{REST_URL}/{mid}", headers=self.get_headers())
                 if r.status_code == 200:
                     mdata = r.json()
                     ver = next((v for v in mdata.get('modelVersions',[]) if v['id'] == data.get('id')), None)
                     if ver and ver.get('images'): img_url = ver['images'][0]['url']
                     elif mdata.get('modelVersions') and mdata['modelVersions'][0].get('images'):
                         img_url = mdata['modelVersions'][0]['images'][0]['url']
             except: pass
        
        if mid and img_url: self.download_preview_image(img_url, mid)

        trained_words = data.get('trainedWords', [])
        current_prompt = self.read_lset_prompt_string(full_path)
        
        updated_prompt = False
        if trained_words and not current_prompt:
            new_prompt = ", ".join(trained_words)
            if self.write_lset(full_path, new_prompt):
                updated_prompt = True

        msg = "Metadata updated."
        if updated_prompt: msg += " Default prompt set in .lset."
        return True, msg

    def resolve_target_folder(self, base_model_name):
        internal_key = CIVIT_TO_WANGP_ARCH.get(base_model_name)
        fallback_path = os.path.abspath("loras")
        if not internal_key: return fallback_path
        try:
            path = self.get_lora_dir(internal_key)
            if path and os.path.isdir(path): return os.path.abspath(path)
        except: pass
        return fallback_path

    def batch_update_metadata(self, state, category, current_files, progress=gr.Progress()):
        self.lora_root = self.discover_lora_root(state)
        files_to_process = []
        if category == "All LoRAs":
            for root, dirs, f_names in os.walk(self.lora_root):
                dirs[:] = [d for d in dirs if not d.startswith('.')]
                rel_root = os.path.relpath(root, self.lora_root)
                if rel_root == ".": rel_root = ""
                for f in f_names:
                    if f.endswith(".safetensors") or f.endswith(".sft"):
                        path = os.path.join(rel_root, f) if rel_root else f
                        files_to_process.append(path)
        else:
            target_dir = os.path.join(self.lora_root, category)
            if os.path.isdir(target_dir):
                files_to_process = self.list_lora_files(target_dir)

        if not files_to_process:
            gr.Warning("No files found to update.")
            return 0

        updated_count = 0
        error_count = 0
        
        for i, item_name in enumerate(progress.tqdm(files_to_process, desc="Updating Metadata")):
            if category == "All LoRAs":
                full_path = os.path.join(self.lora_root, item_name)
            else:
                full_path = os.path.join(self.lora_root, category, item_name)

            if os.path.exists(full_path):
                success, msg = self._fetch_and_process_single_lora(full_path)
                if success: updated_count += 1
                else: error_count += 1
            time.sleep(0.1)

        gr.Info(f"Batch Update Complete. Updated: {updated_count}, Errors: {error_count}")
        return (self.refresh_trigger.value or 0) + 1

    def create_manager_ui(self):
        self.is_initialized = gr.State(False)
        self.refresh_trigger = gr.State(0)
        self.lm_selected = gr.State("")             # selected LoRA, path relative to the loras root
        self.lm_default_triggers = gr.State("")     # CivitAI trigger words, used by "Reset to default"
        self.lm_model_id = gr.State(None)
        self.lm_applied = gr.State({})              # LoRAs applied from this tab: value -> {title, triggers}

        self.manager_to_browser_state = gr.State()

        gr.HTML("<style>.plugin-hidden-ui { display: none !important; }"
                "#lm_mult_note { border-left: 3px solid #f59f00; padding: 4px 10px; }"
                "#lm_desc textarea { font-size: 0.92em; line-height: 1.45; }"
                "#lm_check_note { border-left: 3px solid #f59f00; padding: 4px 10px; margin-top: 10px; opacity: 0.9; }"
                "#lm_guide { border-left: 3px solid #4dabf7; padding: 2px 10px; margin-bottom: 8px; font-size: 0.92em; }</style>")
        self.manager_to_browser_btn = gr.Button(visible=True, elem_id="manager_to_browser_btn", elem_classes=["plugin-hidden-ui"])
        self.lora_selection_bridge = gr.Textbox(elem_id="lora_selection_bridge", visible=True, elem_classes=["plugin-hidden-ui"])

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📂 Library")
                self.category_dropdown = gr.Dropdown(label="Category", choices=[], value=None, interactive=True)

                self.lora_html_list = gr.HTML(elem_id="lora_html_list")

                with gr.Row():
                    self.refresh_btn = gr.Button("🔄 Refresh", size="sm")
                    self.update_all_btn = gr.Button("🔄 Update Metadata", size="sm", variant="secondary")

                with gr.Accordion("⚙️ Settings", open=False):
                    self.api_key = gr.Textbox(
                        label="CivitAI API Key",
                        type="password",
                        # Callables are re-read on every page load, so a refreshed page shows the saved key.
                        value=lambda: self.saved_settings.get("api_key", ""),
                        info="Required for NSFW content and downloading certain models."
                    )
                    gr.Markdown(
                        '🔑 Get your API key from '
                        '[civitai.com/user/account](https://civitai.com/user/account) '
                        'by clicking **“Add API key”** under the **API Keys** section.'
                    )
                    self.auto_fetch_chk = gr.Checkbox(
                        label="Auto-fetch from CivitAI on select",
                        value=lambda: self.saved_settings.get("auto_fetch", False)
                    )
                    self.preview_mode = gr.Radio(
                        label="Preview Download Mode",
                        choices=["Image Thumbnail (First Frame)", "Original Media (Video/Image)"],
                        value=lambda: self.saved_settings.get("preview_mode", "Image Thumbnail (First Frame)")
                    )
                    self.save_settings_btn = gr.Button("💾 Save Settings", size="sm")

            with gr.Column(scale=2):
                gr.Markdown("**How to use this tab**\n"
                            "1. Select a LoRA in the library on the left, then use this pane to review its trigger words "
                            "and multiplier and apply them to the generator.\n"
                            "2. To use several LoRAs together, repeat step 1 for each one using **➕ Apply and Stay Here**, "
                            "then switch to the generator.\n"
                            "3. Can't see a LoRA you just downloaded? Click **🔄 Refresh** under the library.",
                            elem_id="lm_guide")
                self.lm_empty = gr.Markdown("*Select a LoRA in the library to see its details and add it to the generator.*")
                with gr.Column(visible=False) as self.lm_details:
                    self.lm_header = gr.HTML()
                    with gr.Row():
                        self.lm_fetch_btn = gr.Button("🌐 Fetch / Update CivitAI Info", size="sm")
                        self.lm_browse_btn = gr.Button("🔍 Open in CivitAI Browser", size="sm", interactive=False)
                    self.lm_desc = gr.Textbox(label="Description", lines=5, max_lines=5, interactive=False,
                                              elem_id="lm_desc", autoscroll=False)

                    with gr.Row(equal_height=True):
                        self.lm_use_triggers = gr.Checkbox(label="Add to prompt", value=True, scale=0, min_width=170)
                        self.lm_triggers = gr.Textbox(label="Trigger Words", lines=2, max_lines=4, scale=5,
                                                      placeholder="No trigger words. Type your own if the LoRA needs any.")
                        with gr.Column(scale=0, min_width=180):
                            self.lm_reset_triggers = gr.Button("↺ Reset to default", size="sm")
                            self.lm_copy_triggers = gr.Button("📋 Copy to Clipboard", size="sm")

                    with gr.Row(equal_height=True):
                        self.lm_use_mult = gr.Checkbox(label="Set multiplier", value=True, scale=0, min_width=170)
                        self.lm_mult = gr.Textbox(label="LoRA Multiplier", value="1.0", scale=2, max_lines=1)
                        with gr.Column(scale=3):
                            gr.Markdown("⚠️ **Check the description above.** Many LoRAs recommend a specific strength "
                                        "(for example 0.6–0.8). 1.0 is only a starting point. WanGP formats such as "
                                        "`0.8;0.5` (per phase) also work here.", elem_id="lm_mult_note")

                    with gr.Row():
                        self.lm_apply_switch_btn = gr.Button("✨ Apply and Switch to Generator", variant="primary")
                        self.lm_apply_stay_btn = gr.Button("➕ Apply and Stay Here", variant="secondary")
                    self.lm_status = gr.Markdown("")

                # Always visible: filled when the tab is first opened, then by Apply or the Sync button.
                with gr.Row(equal_height=True):
                    gr.Markdown("**LoRAs in the generator**")
                    self.lm_sync_btn = gr.Button("🔄 Sync from Generator", size="sm", scale=0, min_width=180)
                self.lm_applied_list = gr.HTML("<div style='opacity:0.7'>Loading the generator's LoRAs…</div>")
                gr.Markdown("⚠️ **Double-check before generating.** Trigger words are simply added to the end of each "
                            "prompt line, and the LoRA and multiplier are added to the generator's LoRA settings. "
                            "Review both in the generator before you start. Some models use a strict prompt format "
                            "(for example MiniMax, with separate sections), so you may need to move the trigger words "
                            "into the right section of the prompt by hand.", elem_id="lm_check_note")

        self.on_tab_outputs = [self.is_initialized, self.category_dropdown, self.lora_html_list]
        log("LoRA Manager UI built (on_tab_outputs: is_initialized, category_dropdown, lora_html_list)")

        self.category_dropdown.change(self.render_lora_grid, [self.state, self.category_dropdown, self.lm_selected], [self.lora_html_list])
        self.refresh_btn.click(self.ui_refresh_click, [self.state, self.category_dropdown, self.lm_selected], [self.category_dropdown, self.lora_html_list])
        self.update_all_btn.click(self.batch_update_metadata, [self.state, self.category_dropdown, self.lm_selected], [self.refresh_trigger]).then(
            self.render_lora_grid, [self.state, self.category_dropdown, self.lm_selected], [self.lora_html_list])

        def save_manager_settings(key, auto, mode):
            self.save_settings_to_disk(api_key=key, auto_fetch=auto, preview_mode=mode)
            gr.Info("Settings saved!")

        self.save_settings_btn.click(
            save_manager_settings,
            inputs=[self.api_key, self.auto_fetch_chk, self.preview_mode],
            outputs=None
        )

        detail_outputs = [self.lm_selected, self.lm_empty, self.lm_details, self.lm_header, self.lm_desc,
                          self.lm_triggers, self.lm_default_triggers, self.lm_mult, self.lm_model_id,
                          self.lm_browse_btn, self.lm_status]
        # show_progress hidden: the details column becomes visible in this same update, and its children would otherwise
        # keep a stale 'processing' overlay. Loading is near-instant unless auto-fetch looks the file up on CivitAI.
        self.lora_selection_bridge.change(self.show_lora_details, [self.state, self.lora_selection_bridge, self.auto_fetch_chk, self.api_key],
                                          detail_outputs, show_progress="hidden")
        self.lm_fetch_btn.click(self.refetch_lora_details, [self.state, self.lm_selected, self.api_key], detail_outputs).then(
            self.render_lora_grid, [self.state, self.category_dropdown, self.lm_selected], [self.lora_html_list])

        # Trigger words: edits are remembered in the LoRA's .lset file; Reset restores CivitAI's list.
        self.lm_triggers.blur(self.save_lora_triggers, [self.state, self.lm_selected, self.lm_triggers], None)
        self.lm_reset_triggers.click(lambda d: d, [self.lm_default_triggers], [self.lm_triggers]).then(
            self.save_lora_triggers, [self.state, self.lm_selected, self.lm_triggers], None)
        self.lm_copy_triggers.click(fn=None, inputs=[self.lm_triggers], outputs=None,
                                    js="(t) => { window.loraManagerCopy(t); }").then(
            lambda t: gr.Info("Trigger words copied to clipboard.") if (t or "").strip() else gr.Warning("No trigger words to copy."),
            [self.lm_triggers], None)


        self.lm_browse_btn.click(fn=lambda m: m, inputs=[self.lm_model_id], outputs=[self.manager_to_browser_state]).then(
            fn=None, js="window.triggerManagerToBrowser")

        apply_inputs = [self.state, self.lm_selected, self.lm_use_triggers, self.lm_triggers, self.lm_use_mult, self.lm_mult,
                        self.lm_applied, self.prompt, self.loras_choices]
        apply_outputs = [self.prompt, self.loras_choices]
        if self.loras_multipliers is not None:
            apply_inputs.append(self.loras_multipliers)
            apply_outputs.append(self.loras_multipliers)
        apply_outputs += [self.main_tabs, self.lm_status, self.lm_applied, self.lm_applied_list]
        self.lm_apply_switch_btn.click(functools.partial(self.apply_lora_to_generator, True), apply_inputs, apply_outputs)
        self.lm_apply_stay_btn.click(functools.partial(self.apply_lora_to_generator, False), apply_inputs, apply_outputs)

        # Pull the generator's current LoRAs and multipliers into the reference list.
        sync_inputs = [self.state, self.lm_applied, self.prompt, self.loras_choices]
        if self.loras_multipliers is not None: sync_inputs.append(self.loras_multipliers)
        self.lm_sync_btn.click(functools.partial(self.sync_from_generator, True), sync_inputs, [self.lm_applied, self.lm_applied_list])
        # First time the tab opens, on_tab_select flips is_initialized False -> True: fill the list silently.
        # (Later visits don't change it, so they don't re-sync; the button handles that.)
        self.is_initialized.change(functools.partial(self.sync_from_generator, False), sync_inputs,
                                   [self.lm_applied, self.lm_applied_list], show_progress="hidden")

    def create_browser_ui(self):
        self.civit_items = gr.State([])
        self.civit_nav = gr.State({})
        self.civit_model_data = gr.State({})

        self.bridge_input = gr.Textbox(elem_id="civit_bridge_input", visible=True, elem_classes=["plugin-hidden-ui"])
        self.browser_bridge_trigger = gr.Button(visible=False)

        # Drop saved selections that CivitAI no longer offers (avoids invalid dropdown values).
        d_sort = self.saved_settings.get("sort", "Highest Rated")
        if d_sort not in SORT_OPTIONS: d_sort = "Highest Rated"
        d_period = self.saved_settings.get("period", "AllTime")
        if d_period not in PERIOD_OPTIONS: d_period = "AllTime"
        d_nsfw = self.saved_settings.get("nsfw", True)
        d_hide_paid = bool(self.saved_settings.get("hide_paid", False))
        d_types = [t for t in self.saved_settings.get("types", ["Checkpoint", "LORA"]) if t in self.civit_model_types]
        d_base = [b for b in self.saved_settings.get("base", DEFAULT_BASE_SELECTION) if b in self.civit_base_models]
        d_page_size = self.saved_settings.get("page_size", 20)
        if d_page_size not in PAGE_SIZE_OPTIONS: d_page_size = 20

        with gr.Tabs() as self.civit_tabs:
            with gr.Tab("Browse", id="browse_tab"):
                with gr.Row():
                    with gr.Column(scale=1, min_width=250):
                        self.query = gr.Textbox(
                            label="Search",
                            placeholder="Name or keywords, @username, model ID or CivitAI URL",
                            info="Press Enter to search. Leave empty to browse."
                        )
                        with gr.Accordion("Filters", open=True):
                            self.sort = gr.Dropdown(SORT_OPTIONS, value=d_sort, label="Sort",
                                                    info="'Relevance' ranks text searches by match quality.")
                            self.period = gr.Dropdown(PERIOD_OPTIONS, value=d_period, label="Period",
                                                      info="Time window for browsing. Ignored for text searches.")
                            with gr.Row():
                                self.nsfw = gr.Checkbox(label="NSFW", value=d_nsfw)
                                self.hide_paid = gr.Checkbox(label="Hide Paid", value=d_hide_paid,
                                                             info="Hide models that need payment (paid / early access).")
                            self.types = gr.Dropdown(self.civit_model_types, value=d_types, multiselect=True,
                                                     filterable=True, label="Types")
                            self.base_search = gr.Textbox(
                                label="Find Base Models",
                                placeholder="e.g. wan 2.2, flux, ltx, qwen",
                                info=f"{len(self.civit_base_models)} base models from {self.enums_source}. Words can be in any order."
                            )
                            with gr.Row():
                                self.base_add_matches = gr.Button("➕ Select all matches", size="sm")
                                self.base_clear = gr.Button("✖ Clear selection", size="sm")
                            self.base = gr.Dropdown(self.civit_base_models, value=d_base, multiselect=True,
                                                    filterable=True, label="Base Models",
                                                    info="Leave empty for all base models.")
                            self.page_size = gr.Dropdown(PAGE_SIZE_OPTIONS, value=d_page_size, label="Results per page")
                        self.search_btn = gr.Button("Search / Browse", variant="primary")
                        self.status = gr.Markdown("Ready")
                    with gr.Column(scale=3):
                        pager_top = self._build_pager("civit_pager_top")
                        self.html_results = gr.HTML()
                        pager_bottom = self._build_pager("civit_pager_bottom")
                self.pager_outputs = list(pager_top) + list(pager_bottom)

            with gr.Tab("Details", id="details_tab"):
                self.back_btn = gr.Button("← Back to Browse")
                self.detail_header = gr.HTML()
                with gr.Row():
                    self.ver_dd = gr.Dropdown(label="Version", interactive=True)
                    self.file_dd = gr.Dropdown(label="File", interactive=True)
                
                with gr.Row():
                    self.target_folder = gr.Textbox(label="Target Folder / Category", value="loras", interactive=True, scale=2)
                    self.save_name = gr.Textbox(label="Save As (file name)", interactive=True, scale=2,
                                                info="Taken from CivitAI; edit to rename. Existing files are never overwritten.")

                self.dl_btn = gr.Button("Download to Wan2GP", variant="primary")
                self.dl_status = gr.Textbox(label="Download Status", interactive=False)
                self.media_area = gr.HTML()

        self.manager_to_browser_btn.click(self.bridge_manager_to_browser, inputs=[self.manager_to_browser_state], outputs=[self.main_tabs, self.bridge_input, self.browser_bridge_trigger])

        def save_browser_settings(sort, period, nsfw, hide_paid, types, base, page_size):
            self.save_settings_to_disk(sort=sort, period=period, nsfw=nsfw, hide_paid=hide_paid, types=types, base=base, page_size=page_size)

        save_inputs = [self.sort, self.period, self.nsfw, self.hide_paid, self.types, self.base, self.page_size]
        for comp in save_inputs:
            comp.change(save_browser_settings, inputs=save_inputs, outputs=None)

        # Base model finder: narrows the dropdown to matches (selected models always stay listed).
        self.base_search.change(self.filter_base_choices, [self.base_search, self.base], [self.base])
        self.base_add_matches.click(self.select_base_matches, [self.base_search, self.base], [self.base])
        self.base_clear.click(self.filter_base_choices, [self.base_search, gr.State([])], [self.base])

        # Period has no effect on text search, so grey it out while a query is typed.
        self.query.change(lambda q: gr.update(interactive=not (q or "").strip()), [self.query], [self.period])

        search_inputs = [self.query, self.sort, self.period, self.types, self.base, self.nsfw, self.page_size, self.api_key, self.hide_paid]
        page_outputs = [self.html_results, self.civit_items, self.civit_nav, self.status] + self.pager_outputs
        scroll_js = "() => { const el = document.getElementById('civit_pager_top'); if (el) el.scrollIntoView({behavior: 'smooth', block: 'start'}); }"

        self.search_btn.click(self.run_search, search_inputs, page_outputs)
        self.query.submit(self.run_search, search_inputs, page_outputs)
        for prev_btn, next_btn in ((pager_top[0], pager_top[2]), (pager_bottom[0], pager_bottom[2])):
            prev_btn.click(self.prev_page, [self.civit_nav, self.api_key], page_outputs).then(fn=None, js=scroll_js)
            next_btn.click(self.next_page, [self.civit_nav, self.api_key], page_outputs).then(fn=None, js=scroll_js)

        self.bridge_input.change(self.on_select_model, [self.bridge_input, self.civit_items, self.api_key], [self.civit_tabs, self.detail_header, self.ver_dd, self.civit_model_data, self.status, self.target_folder]).then(self.update_version_files, [self.ver_dd, self.civit_model_data], [self.file_dd, self.media_area, self.target_folder])
        self.ver_dd.change(self.update_version_files, [self.ver_dd, self.civit_model_data], [self.file_dd, self.media_area, self.target_folder])

        self.back_btn.click(lambda: gr.Tabs(selected="browse_tab"), None, self.civit_tabs)
        self.file_dd.change(self.suggest_save_name, [self.file_dd, self.civit_model_data], [self.save_name])
        self.dl_btn.click(self.download_model, [self.file_dd, self.api_key, self.state, self.civit_model_data, self.target_folder, self.save_name], [self.dl_status])
        log(f"CivitAI Browser UI built: {len(self.civit_base_models)} base models, {len(self.civit_model_types)} types, "
            f"saved filters sort={d_sort!r} period={d_period!r} types={d_types} base={d_base} page_size={d_page_size}")

    def match_base_models(self, text):
        """All base models containing every word of `text` (case-insensitive, any order)."""
        words = (text or "").lower().split()
        if not words: return list(self.civit_base_models)
        return [b for b in self.civit_base_models if all(w in b.lower() for w in words)]

    def filter_base_choices(self, text, selected):
        selected = list(selected or [])
        matches = set(self.match_base_models(text))
        choices = [b for b in self.civit_base_models if b in matches or b in selected]
        if (text or "").strip():
            info = f"{len(matches)} match{'es' if len(matches) != 1 else ''} for “{text.strip()}” · {len(selected)} selected"
        else:
            info = "Leave empty for all base models."
        return gr.update(choices=choices, value=selected, info=info)

    def select_base_matches(self, text, selected):
        if not (text or "").strip():
            gr.Warning("Type something in 'Find Base Models' first.")
            return gr.update()
        merged = list(dict.fromkeys(list(selected or []) + self.match_base_models(text)))
        return self.filter_base_choices(text, merged)

    @staticmethod
    def paid_info(model, version=None):
        """(is_paid, tooltip) for a CivitAI model. Uses the model-level hasActivePaidAccess flag
        (what CivitAI's hidePaid filter uses) plus per-version paidAccess / EarlyAccess details."""
        versions = [version] if version else (model.get('modelVersions') or [])
        details = []
        for v in versions:
            pa = v.get('paidAccess') or {}
            if pa.get('permanent'):
                details.append("permanently paid")
            elif pa.get('endsAt') or v.get('earlyAccessDeadline') or v.get('availability') == 'EarlyAccess':
                ends = str(pa.get('endsAt') or v.get('earlyAccessDeadline') or '')[:10]
                details.append(f"paid early access{' until ' + ends if ends else ''}")
        is_paid = bool(model.get('hasActivePaidAccess')) or bool(details)
        if not is_paid: return False, ""
        tip = "Paid model - needs payment (Buzz) to download"
        if details: tip += f" ({details[0]})"
        return True, tip

    @staticmethod
    def _nsfw_level(level):
        try: return bool(int(level or 0) & NSFW_LEVEL_BITS)
        except (TypeError, ValueError): return False

    @classmethod
    def is_nsfw_model(cls, model):
        """NSFW if any NSFW marker is present: the nsfw flag, an 'nsfw' tag, or an R+ bit in nsfwLevel."""
        if not model: return False
        if model.get('nsfw') is True or cls._nsfw_level(model.get('nsfwLevel')): return True
        return any(str(t).strip().lower() == 'nsfw' for t in (model.get('tags') or []))

    @classmethod
    def is_nsfw_image(cls, img):
        if not img: return False
        flag = img.get('nsfw')
        return cls._nsfw_level(img.get('nsfwLevel')) or (flag not in (None, False, '', 'None', 'False'))

    @staticmethod
    def civitai_site(nsfw):
        """civitai.red for NSFW content, civitai.com otherwise."""
        return CIVITAI_NSFW_HOST if nsfw else CIVITAI_HOST

    @staticmethod
    def civitai_image_id(img):
        """CivitAI image/video ID. The full-model endpoint omits 'id', but the media file is named <id>.<ext>."""
        if isinstance(img.get('id'), int): return img['id']
        m = re.search(r"/(\d+)\.[A-Za-z0-9]+(?:\?.*)?$", img.get('url') or "")
        return int(m.group(1)) if m else None

    def _build_pager(self, elem_id):
        with gr.Row(elem_id=elem_id, equal_height=True):
            prev_btn = gr.Button("◀ Prev", size="sm", interactive=False, scale=0, min_width=90)
            label = gr.Markdown("")
            next_btn = gr.Button("Next ▶", size="sm", interactive=False, scale=0, min_width=90)
        return prev_btn, label, next_btn

    @staticmethod
    def list_lora_files(folder):
        """LoRA files under folder, including subfolders (WanGP supports them), as paths relative to folder."""
        found = []
        for root, dirs, f_names in os.walk(folder):
            dirs[:] = [d for d in dirs if not d.startswith('.')]
            rel_root = os.path.relpath(root, folder)
            for f in f_names:
                if f.endswith(".safetensors") or f.endswith(".sft"):
                    found.append(f if rel_root == "." else os.path.join(rel_root, f))
        return found

    def render_lora_grid(self, state, category, selected):
        self.lora_root = self.discover_lora_root(state)
        files = []
        if category == "All LoRAs":
            for root, dirs, f_names in os.walk(self.lora_root):
                dirs[:] = [d for d in dirs if not d.startswith('.')]
                rel_root = os.path.relpath(root, self.lora_root)
                if rel_root == ".": rel_root = ""
                for f in f_names:
                    if f.endswith(".safetensors") or f.endswith(".sft"):
                        files.append(os.path.join(rel_root, f) if rel_root else f)
        elif category and os.path.isdir(os.path.join(self.lora_root, category)):
            files = self.list_lora_files(os.path.join(self.lora_root, category))
        files.sort()
        
        html = """<style>
            .lora-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(120px, 1fr)); gap: 8px; max-height: 600px; overflow-y: auto; padding: 4px; }
            .lora-item { background: #252630; border-radius: 6px; overflow: hidden; border: 2px solid transparent; cursor: pointer; position: relative; transition: all 0.2s; aspect-ratio: 1; }
            .lora-item:hover { border-color: #4dabf7; }
            .lora-item.selected { border-color: #4dabf7; box-shadow: 0 0 0 2px rgba(77, 171, 247, 0.4); }
            .lora-thumb { width: 100%; height: 100%; object-fit: cover; background: #111; display: block; }
            .lora-name { position: absolute; bottom: 0; left: 0; width: 100%; background: rgba(0, 0, 0, 0.7); color: white !important; padding: 4px 6px; font-size: 11px; line-height: 1.2; font-weight: 600; text-shadow: none; z-index: 5; box-sizing: border-box; word-break: break-word; overflow-wrap: anywhere; pointer-events: none; -webkit-font-smoothing: antialiased; }
            .lora-check { position: absolute; top: 4px; right: 4px; width: 18px; height: 18px; border-radius: 50%; background: #4dabf7; display: none; align-items: center; justify-content: center; color: white; font-size: 12px; font-weight: bold; z-index: 10; box-shadow: 0 2px 4px rgba(0,0,0,0.3); }
            .lora-item.selected .lora-check { display: flex; }
        </style><div class="lora-grid">"""
        
        for f in files:
            rel = f if category == "All LoRAs" else os.path.join(category, f)
            full_path = os.path.join(self.lora_root, rel)
            meta = self.read_lora_metadata(full_path)
            model_id = (meta or {}).get('modelId')
            title = html_lib.escape(self.lora_title(full_path, meta))

            _, img_path = self.get_local_preview_path(model_id)
            is_video = img_path and (img_path.endswith('.mp4') or img_path.endswith('.webm'))
            img_content = ""
            if img_path:
                if is_video: img_content = f'<video src="{img_path}" class="lora-thumb" autoplay loop muted playsinline></video>'
                else: img_content = f'<img src="{img_path}" class="lora-thumb" loading="lazy">'
            else: img_content = f'<img src="{PLACEHOLDER_B64}" class="lora-thumb" loading="lazy">'
            
            rel_key = rel.replace(os.sep, "/")
            sel_class = "selected" if selected and rel_key == str(selected).replace(os.sep, "/") else ""
            js_arg = html_lib.escape(json.dumps(rel_key), quote=True)  # safe inside onclick="..."
            html += f"""<div class="lora-item {sel_class}" onclick="selectLoraCard(this, {js_arg})" title="{html_lib.escape(rel_key, quote=True)}"><div class="lora-check">✓</div>{img_content}<div class="lora-name">{title}</div></div>"""
        html += "</div>"
        return html

    def ui_refresh_click(self, state, sel, selected_list):
        _, dd, html = self.force_refresh(state, sel, selected_list)
        return dd, html

    def force_refresh(self, state, sel, selected_list=None):
        self.lora_root = self.discover_lora_root(state)
        dmap = self.build_category_map()
        folders = []
        if os.path.isdir(self.lora_root):
            for d in sorted([x for x in os.listdir(self.lora_root) if os.path.isdir(os.path.join(self.lora_root, x)) and not x.startswith('.')]):
                folders.append((dmap.get(d, d), d))
        choices = [("All LoRAs", "All LoRAs")] + folders
        val = sel if sel and sel in [c[1] for c in choices] else "All LoRAs"
        if val == "All LoRAs":
            try:
                td = self.get_lora_dir(self.get_state_model_type(state))
                tf = os.path.basename(td)
                if tf in [c[1] for c in choices]: val = tf
            except: pass
        return True, gr.update(choices=choices, value=val), self.render_lora_grid(state, val, selected_list or "")

    # ---------- CivitAI search & pagination ----------
    #
    # Everything goes through the public REST API (/api/v1/models), which supports
    # query + types + baseModels + nsfw + sort together. Pages are cursor-based:
    # nav["cursors"][i] is the cursor that loads page i (page 0 = None), so Prev/Next
    # can move freely without re-running the whole search.

    @staticmethod
    def parse_model_ref(query):
        """Return a model ID if the query is a bare ID or a civitai.com/models/<id> URL."""
        q = (query or "").strip()
        if q.isdigit(): return int(q)
        m = re.search(r"civitai\.(?:com|green|red)/models/(\d+)", q)
        return int(m.group(1)) if m else None

    def build_search_params(self, query, sort, period, types, base, nsfw, page_size, hide_paid=False):
        q = (query or "").strip()
        params = {"limit": int(page_size or 20), "nsfw": "true" if nsfw else "false"}
        if hide_paid: params["hidePaid"] = "true"  # server-side filter, same as the CivitAI website
        if types: params["types"] = list(types)
        if base: params["baseModels"] = list(base)

        if q.startswith("@") and len(q) > 1:
            params["username"] = q[1:].strip()
        elif q:
            params["query"] = q

        if "query" in params:
            # Text search: period is not applied (CivitAI returns empty/odd pages when combined).
            if sort and sort != "Relevance": params["sort"] = sort
        else:
            params["sort"] = sort if sort and sort != "Relevance" else "Highest Rated"
            params["period"] = period or "AllTime"
        return params

    def fetch_page(self, params, cursor, key):
        """Fetch one page. Returns (items, next_cursor). Skips a few empty-but-continuing pages."""
        for _ in range(3):
            p = dict(params)
            if cursor: p["cursor"] = cursor
            r = requests.get(REST_URL, headers=self.get_headers(key), params=p, timeout=30)
            r.raise_for_status()
            data = r.json()
            items = data.get("items", []) or []
            meta = data.get("metadata", {}) or {}
            log(f"GET {r.url} -> HTTP {r.status_code}, {len(items)} items, nextCursor={meta.get('nextCursor')!r}")
            nxt = meta.get("nextCursor")
            if nxt is None and meta.get("nextPage"):
                nxt = (parse_qs(urlparse(meta["nextPage"]).query).get("cursor") or [None])[0]
            if items or not nxt or str(nxt) == str(cursor):
                return items, (nxt if items else None)
            cursor = nxt
        return [], None

    def _pager_updates(self, nav, count):
        page = nav.get("page", 0)
        has_prev = page > 0
        has_next = bool(nav.get("has_next"))
        if count:
            size = nav.get("params", {}).get("limit", count)
            start = page * size + 1
            label = f"<div style='text-align:center'>Page <b>{page + 1}</b> · results {start}–{start + count - 1}{'' if has_next else ' (last page)'}</div>"
        else:
            label = ""
        one = [gr.update(interactive=has_prev), label, gr.update(interactive=has_next)]
        return one + one

    def _page_result(self, nav, items, status):
        hide_nsfw = nav.get("params", {}).get("nsfw") == "false"
        return [self.render_html_grid(items, hide_nsfw), items, nav, status] + self._pager_updates(nav, len(items))

    def _load_page(self, nav, page, key):
        """Load page index `page` of the search described by nav. On error keep the old page."""
        cursors = list(nav.get("cursors", [None]))
        if page < 0 or page >= len(cursors):
            return [gr.update(), gr.update(), nav, gr.update()] + [gr.update()] * 6
        try:
            items, nxt = self.fetch_page(nav["params"], cursors[page], key)
        except Exception as e:
            print(f"[LoRA Manager] CivitAI request failed: {e}")
            return [gr.update(), gr.update(), nav, f"⚠️ CivitAI request failed: {e}"] + [gr.update()] * 6

        cursors = cursors[:page + 1]
        if nxt: cursors.append(nxt)
        new_nav = dict(nav, cursors=cursors, page=page, has_next=bool(nxt))
        if not items:
            status = "No models found. Try removing some filters." if page == 0 else "No more results."
        else:
            status = f"{nav.get('label', 'Results')} · page {page + 1}"
        return self._page_result(new_nav, items, status)

    def run_search(self, query, sort, period, types, base, nsfw, page_size, key, hide_paid=False):
        mid = self.parse_model_ref(query)
        if mid:
            nav = {"params": {"nsfw": "true"}, "cursors": [None], "page": 0, "has_next": False}
            try:
                r = requests.get(f"{REST_URL}/{mid}", headers=self.get_headers(key), timeout=30)
                r.raise_for_status()
                return self._page_result(nav, [r.json()], f"Model #{mid}")
            except Exception as e:
                return self._page_result(nav, [], f"⚠️ Model #{mid} not found: {e}")

        params = self.build_search_params(query, sort, period, types, base, nsfw, page_size, hide_paid)
        if "query" in params: label = f"Search “{params['query']}”"
        elif "username" in params: label = f"Models by @{params['username']}"
        else: label = f"Browse · {params['sort']} · {params['period']}"
        nav = {"params": params, "cursors": [None], "page": 0, "has_next": False, "label": label}
        return self._load_page(nav, 0, key)

    def next_page(self, nav, key):
        if not nav or not nav.get("has_next"):
            return [gr.update(), gr.update(), nav, gr.update()] + [gr.update()] * 6
        return self._load_page(nav, nav.get("page", 0) + 1, key)

    def prev_page(self, nav, key):
        if not nav or nav.get("page", 0) <= 0:
            return [gr.update(), gr.update(), nav, gr.update()] + [gr.update()] * 6
        return self._load_page(nav, nav["page"] - 1, key)

    def thumb_url(self, url, is_video):
        """Turn a CivitAI media URL into a ~450px thumbnail URL."""
        if not url: return ""
        if "http" not in url: return self.construct_media_url(url, THUMB_WIDTH, is_video)
        if "/original=true/" in url:
            return url.replace("/original=true/", f"/width={THUMB_WIDTH}/")
        return url

    def render_html_grid(self, items, hide_nsfw=False):
        if not items:
            return "<div style='color:#888; padding:20px; text-align:center; font-size:1.2em;'>No models found.</div>"

        html = """<style>.civit-grid {display: grid;grid-template-columns: repeat(auto-fill, minmax(240px, 1fr));gap: 16px;padding: 10px;font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;}.civit-card {background-color: #252630;border-radius: 12px;overflow: hidden;position: relative;padding-top: 150%;cursor: pointer;border: 1px solid #373a40;transition: transform 0.2s;box-sizing: border-box;}.civit-card:hover {transform: translateY(-4px);border-color: #4dabf7;box-shadow: 0 10px 20px rgba(0,0,0,0.5);}.civit-media-container {position: absolute;top: 0;left: 0;width: 100%;height: 100%;background: #101113;z-index: 1;}.civit-media {width: 100% !important;height: 100% !important;object-fit: cover !important;display: block;}.civit-overlay {position: absolute;bottom: 0;left: 0;right: 0;background: linear-gradient(to top, rgba(0,0,0,0.95) 0%, rgba(0,0,0,0.6) 60%, transparent 100%);padding: 50px 12px 12px 12px;pointer-events: none;z-index: 2;}.civit-title {color: #ffffff !important;font-weight: 700;font-size: 1rem;line-height: 1.3;text-shadow: 0 2px 3px rgba(0,0,0,1);margin-bottom: 6px;display: -webkit-box;-webkit-line-clamp: 3;-webkit-box-orient: vertical;overflow: hidden;}.civit-meta {display: flex;justify-content: space-between;align-items: center;font-size: 0.8rem;}.civit-paid {display: inline-block;background: #f59f00;color: #111 !important;font-weight: 800;font-size: 0.85rem;line-height: 1;padding: 3px 6px;border-radius: 4px;margin-right: 6px;vertical-align: 2px;text-shadow: none;pointer-events: auto;cursor: help;}.civit-badge {background: rgba(34, 139, 230, 0.9);color: #fff;padding: 3px 6px;border-radius: 4px;font-size: 0.75rem;font-weight: 500;}</style><div class="civit-grid">"""

        for item in items:
            mid = item.get('id')
            if not isinstance(mid, int): continue
            name = html_lib.escape(item.get('name') or 'Unknown')
            is_paid, paid_tip = self.paid_info(item)
            paid_html = f'<span class="civit-paid" title="{html_lib.escape(paid_tip, quote=True)}">$</span>' if is_paid else ""
            stats = item.get('stats', {}) or {}
            thumbs = stats.get('thumbsUpCount', stats.get('favoriteCount', 0)) or 0
            dls = stats.get('downloadCount', 0) or 0
            dls_str = f"{dls/1000:.1f}k" if dls > 1000 else str(dls)
            mtype = html_lib.escape(item.get('type') or 'Model')
            media_html = ""
            imgs = item.get('images', [])
            if not imgs and 'modelVersions' in item and item['modelVersions']: imgs = item['modelVersions'][0].get('images', [])
            imgs = [i for i in (imgs or []) if i.get('url')]
            if hide_nsfw:
                imgs = [i for i in imgs if (i.get('nsfwLevel') or 1) <= 1 and i.get('nsfw') in (None, False, "None")]

            if imgs:
                first = imgs[0]
                url = first.get('url')
                is_vid = first.get('type') == 'video' or url.endswith(('.mp4', '.webm'))
                src = html_lib.escape(self.thumb_url(url, is_vid), quote=True)

                if is_vid:
                    media_html = f'<video class="civit-media" src="{src}" autoplay loop muted playsinline preload="metadata"></video>'
                else:
                    _, local_url = self.get_local_preview_path(mid)
                    if local_url: media_html = f'<img class="civit-media" src="{local_url}" loading="lazy" alt="preview">'
                    else: media_html = f'<img class="civit-media" src="{src}" loading="lazy" alt="preview">'
            else:
                media_html = '<div class="civit-media" style="display:flex;align-items:center;justify-content:center;color:#666;background:#222;">No Preview</div>'

            html += f"""<div class="civit-card" onclick="window.civitSelectCard({mid})"><div class="civit-media-container">{media_html}</div><div class="civit-overlay"><div class="civit-title">{paid_html}{name}</div><div class="civit-meta"><span class="civit-badge">{mtype}</span><span style="color: #ffffff; text-shadow: 0 1px 3px rgba(0,0,0,1); font-weight: 600;">👍 {thumbs} · ⬇ {dls_str}</span></div></div></div>"""

        html += "</div>"
        return html

    def on_select_model(self, model_id_str, current_items, api_key):
        if not model_id_str:
            return gr.update(), "", gr.update(), {}, "Ready", gr.update(value="loras")
        
        try: mid = int(model_id_str)
        except: return gr.update(), "", gr.update(), {}, "Invalid ID", gr.update()

        preview = next((x for x in (current_items or []) if x.get('id') == mid), {})
        full_data = preview
        try:
            r = requests.get(f"{REST_URL}/{mid}", headers=self.get_headers(api_key))
            if r.status_code == 200: full_data = r.json()
        except: pass
        
        name = full_data.get('name', 'Unknown')
        creator = (full_data.get('creator') or {}).get('username') or 'Unknown'
        desc = full_data.get('description') or 'No description.'
        site = self.civitai_site(self.is_nsfw_model(full_data))
        model_url = f"{site}/models/{mid}"
        name_link = (f"<a href='{model_url}' target='_blank' rel='noopener noreferrer' class='civit-title-link' "
                     f"title='Open this model on CivitAI'>{html_lib.escape(name)} <span style='font-size:0.6em;'>↗</span></a>")
        creator_html = html_lib.escape(creator)
        if creator != 'Unknown':
            creator_html = (f"<a href='{site}/user/{html_lib.escape(creator, quote=True)}' target='_blank' "
                            f"rel='noopener noreferrer' class='civit-plain-link'>{creator_html}</a>")
        tags = ", ".join(full_data.get('tags', []))

        versions = full_data.get('modelVersions', [])
        if not versions and 'version' in full_data: versions = [full_data['version']]

        default_ver = versions[0] if versions else {}
        is_checkpoint = False

        for f in default_ver.get('files', []):
            if f.get('metadata', {}).get('size') == 'full':
                is_checkpoint = True
                break

        if not is_checkpoint and full_data.get('type') == 'Checkpoint':
            is_checkpoint = True

        if is_checkpoint:
            target_path = os.path.abspath("ckpts")
        else:
            base_model = default_ver.get('baseModel', 'Unknown')
            target_path = self.resolve_target_folder(base_model)

        is_paid, paid_tip = self.paid_info(full_data)
        paid_badge = (f"<span title='{html_lib.escape(paid_tip, quote=True)}' style='display:inline-block; background:#f59f00; "
                      f"color:#111 !important; font-size:0.6em; font-weight:800; padding:4px 9px; border-radius:6px; "
                      f"margin-right:10px; vertical-align:middle; cursor:help;'>$ Paid</span>") if is_paid else ""
        info_html = f"""<style>.civit-details-box {{background-color: #1f2937; color: #ffffff !important; padding: 20px; border-radius: 12px; border: 1px solid #374151; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;}}.civit-details-box h1 {{ color: #ffffff !important; margin-top: 0; line-height: 1.2; font-size: 1.8em; }}.civit-details-box p, .civit-details-box li, .civit-details-box span, .civit-details-box div {{ color: #e5e7eb !important; line-height: 1.6;}}.civit-details-box a {{ color: #60a5fa !important; text-decoration: underline; }}.civit-details-box strong, .civit-details-box b {{ color: #ffffff !important; font-weight: 700; }}.civit-details-box a.civit-title-link, .civit-details-box a.civit-plain-link {{ color: #ffffff !important; text-decoration: none; }}.civit-details-box a.civit-title-link:hover, .civit-details-box a.civit-plain-link:hover {{ color: #60a5fa !important; text-decoration: underline; }}.civit-badge-prop {{background-color: #374151 !important;color: #ffffff !important;padding: 6px 10px;border-radius: 6px;display: inline-block;font-size: 0.9em;margin-right: 8px;margin-bottom: 8px;border: 1px solid #4b5563;}}</style><div class="civit-details-box"><h1>{paid_badge}{name_link}</h1><div style="margin-bottom: 20px;"><span class="civit-badge-prop">🛠 <b>{creator_html}</b></span><span class="civit-badge-prop">📦 <b>{full_data.get('type')}</b></span><span class="civit-badge-prop">🧩 <b>{default_ver.get('baseModel', 'Unknown')}</b></span><span class="civit-badge-prop">🏷 {tags}</span></div><hr style="border-top: 1px solid #4a4d55; margin-bottom: 20px;"><div>{desc}</div></div>"""
        
        ver_choices = [(f"{v['name']} ({v.get('baseModel','?')})", v['id']) for v in versions]
        first_ver = ver_choices[0][1] if ver_choices else None
        
        return gr.Tabs(selected="details_tab"), info_html, gr.update(choices=ver_choices, value=first_ver), full_data, f"Loaded {name}", target_path

    def update_version_files(self, version_id, model_data):
        if not model_data or not version_id: return gr.update(choices=[]), "", gr.update()
        versions = model_data.get('modelVersions', [])
        if not versions and 'version' in model_data: versions = [model_data['version']]
        version = next((v for v in versions if v['id'] == version_id), None)
        if not version: return gr.update(choices=[]), "Version info missing", gr.update()
        is_checkpoint = False
        
        for f in version.get('files', []):
            if f.get('metadata', {}).get('size') == 'full':
                is_checkpoint = True
                break

        if not is_checkpoint and model_data.get('type') == 'Checkpoint':
             is_checkpoint = True

        if is_checkpoint:
            new_target_folder = os.path.abspath("ckpts")
        else:
            base_model = version.get('baseModel', 'Unknown')
            new_target_folder = self.resolve_target_folder(base_model)

        file_opts = []
        for f in version.get('files', []):
            label = f"{f.get('type','Model')} | {f['name']} | {round(f.get('sizeKB',0)/1024, 2)} MB"
            file_opts.append((label, f['downloadUrl']))

        model_site = self.civitai_site(self.is_nsfw_model(model_data))
        model_page = f"{model_site}/models/{model_data.get('id')}" if model_data.get('id') else model_site
        link_style = ("position:absolute; top:8px; right:8px; z-index:3; background:rgba(17,24,39,0.85); color:#fff !important; "
                      "padding:4px 8px; border-radius:6px; font-size:12px; font-weight:600; text-decoration:none; "
                      "border:1px solid #4b5563; font-family:-apple-system, 'Segoe UI', Roboto, sans-serif;")
        media_html = ("<div style='color:#9ca3af; font-size:0.9em; margin:4px 0 10px;'>"
                      "Click <b>View on CivitAI ↗</b> on a sample to see its generation settings, prompt and comments.</div>"
                      "<div style='display:grid; grid-template-columns:repeat(auto-fill, minmax(250px, 1fr)); gap:15px;'>")
        for img in version.get('images', []):
            url = img.get('url')
            if not url: continue
            is_vid = img.get('type') == 'video' or url.endswith(('.mp4','.webm'))
            src = self.construct_media_url(url, 450, is_vid) if url and "http" not in url else url
            cell_style = "width:100%; aspect-ratio:2/3; background:#000; border-radius:8px; overflow:hidden; border:1px solid #333; position:relative;"
            media_style = "width:100%; height:100%; object-fit:contain; display:block;"
            image_id = self.civitai_image_id(img)
            # Sample's own page (settings/comments); if its ID is unknown, fall back to the model page.
            if image_id:
                sample_url, sample_tip = f"{self.civitai_site(self.is_nsfw_image(img))}/images/{image_id}", "Open this sample on CivitAI (settings, prompt, comments)"
            else:
                sample_url, sample_tip = model_page, "Sample page unavailable - open the model page on CivitAI"
            link_html = (f"<a href='{sample_url}' target='_blank' rel='noopener noreferrer' "
                         f"style=\"{link_style}\" title='{sample_tip}'>View on CivitAI ↗</a>")
            if is_vid:
                poster = self.construct_media_url(url, 450, False) if url and "http" not in url else ""
                media_html += f"<div style='{cell_style}'>{link_html}<video src='{src}' poster='{poster}' loop muted playsinline controls onmouseover=\"this.play()\" onmouseout=\"this.pause()\" style='{media_style}'></video></div>"
            else:
                media_html += f"<div style='{cell_style}'>{link_html}<img src='{src}' loading='lazy' style='{media_style}'></div>"
        media_html += "</div>"
        
        return gr.update(choices=file_opts, value=file_opts[0][1] if file_opts else None), media_html, new_target_folder

    # ---------- Download file naming ----------
    # File stems trainers commonly emit; these say nothing about the LoRA and collide with each other.
    GENERIC_FILE_STEMS = {"lora", "model", "lora_model", "lora_weights", "pytorch_lora_weights", "adapter_model",
                          "diffusion_pytorch_model", "output", "last", "final", "checkpoint", "weights", "untitled"}

    @staticmethod
    def find_version_file(model_data, url):
        """(version, file) dicts for a download URL, or (None, None)."""
        if not model_data or not url: return None, None
        versions = model_data.get('modelVersions', []) or ([model_data['version']] if 'version' in model_data else [])
        for v in versions:
            for f in v.get('files', []):
                if f.get('downloadUrl') == url:
                    return v, f
        return None, None

    @staticmethod
    def sanitize_filename(name):
        """Make a name safe for Windows/Linux file systems."""
        name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '', str(name or ''))
        name = re.sub(r'\s+', '_', name).strip(' ._')
        return name[:150]

    def build_save_name(self, model_data, version, file_info):
        """CivitAI's file name, or '<model>_<version>.<ext>' when that name is missing or generic (e.g. Lora.safetensors)."""
        api_name = self.sanitize_filename((file_info or {}).get('name', ''))
        stem, ext = os.path.splitext(api_name)
        ext = ext or ".safetensors"
        if stem and stem.lower() not in self.GENERIC_FILE_STEMS:
            return stem + ext
        parts = [(model_data or {}).get('name', ''), (version or {}).get('name', '')]
        stem = self.sanitize_filename("_".join(p for p in parts if p)) or stem or f"civitai_{(model_data or {}).get('id', 'model')}"
        return stem + ext

    def suggest_save_name(self, url, model_data):
        version, file_info = self.find_version_file(model_data, url)
        return self.build_save_name(model_data, version, file_info) if file_info else ""

    def resolve_save_path(self, target_dir, requested, model_data, version, file_info):
        """Final, non-colliding path. Keeps the API file's extension if the user's name has none."""
        default = self.build_save_name(model_data, version, file_info)
        fname = self.sanitize_filename(requested) or default
        if not os.path.splitext(fname)[1]:
            fname += os.path.splitext(default)[1]
        stem, ext = os.path.splitext(fname)
        path, n = os.path.join(target_dir, fname), 1
        while os.path.exists(path):
            path = os.path.join(target_dir, f"{stem}_{n}{ext}")
            n += 1
        return path

    def download_model(self, url, key, state, model_data, target_dir_input, save_name=""):
        if not url: return "No file selected"
        is_checkpoint = False

        if model_data.get('type') == 'Checkpoint':
            is_checkpoint = True
        else:
            versions = model_data.get('modelVersions', [])
            found = False
            for v in versions:
                for f in v.get('files', []):
                    if f.get('downloadUrl') == url:
                        if f.get('metadata', {}).get('size') == 'full':
                            is_checkpoint = True
                        found = True
                        break
                if found: break

        if is_checkpoint:
            return self.create_finetune_definition(url, model_data, key, target_dir_input, save_name)

        target_dir = target_dir_input.strip()
        if not target_dir: target_dir = "loras"
        
        if not os.path.exists(target_dir):
            try:
                os.makedirs(target_dir, exist_ok=True)
            except Exception as e:
                return f"Error creating directory '{target_dir}': {e}"

        try:
            r = requests.get(url, headers=self.get_headers(key), stream=True)
            r.raise_for_status()

            # Name comes from the API (or the user), never from the download's Content-Disposition,
            # which is often a generic "Lora.safetensors" that overwrote earlier downloads.
            selected_version, file_info = self.find_version_file(model_data, url)
            save_path = self.resolve_save_path(target_dir, save_name, model_data, selected_version, file_info)

            with open(save_path, 'wb') as f:
                for chunk in r.iter_content(1024*1024): f.write(chunk)

            mid = model_data.get('id')
            if mid and selected_version:
                json_path = self.get_civitai_json_path(save_path)

                meta_payload = selected_version.copy()
                meta_payload['modelId'] = mid
                meta_payload['model'] = {
                    'name': model_data.get('name'),
                    'type': model_data.get('type'),
                    'nsfw': model_data.get('nsfw'),
                    'poi': model_data.get('poi')
                }
                
                try:
                    with open(json_path, 'w', encoding='utf-8') as f:
                        json.dump(meta_payload, f, indent=4)
                except Exception as e:
                    print(f"Error saving metadata JSON: {e}")

                _, local_prev = self.get_local_preview_path(mid)
                if not local_prev:
                    images = selected_version.get('images', [])
                    if not images: images = model_data.get('images', [])
                    
                    if images:
                        self.download_preview_image(images[0]['url'], mid)

                triggers = selected_version.get('trainedWords', [])
                if triggers:
                    self.write_lset(save_path, ", ".join(triggers))

            return f"Saved to {save_path}"
        except Exception as e: 
            traceback.print_exc()
            return f"Error: {e}"

    def create_finetune_definition(self, download_url, model_data, api_key, target_dir=None, save_name=""):
        civit_base = "Unknown"
        versions = model_data.get('modelVersions', [])
        selected_version = None
        for v in versions:
            for f in v.get('files', []):
                if f['downloadUrl'] == download_url:
                    selected_version = v
                    break
            if selected_version: break
        
        if not selected_version and versions: selected_version = versions[0]
        if selected_version: civit_base = selected_version.get('baseModel', 'Unknown')
        wangp_arch = CIVIT_TO_WANGP_ARCH.get(civit_base)
        
        if not wangp_arch:
            return f"Error: Could not map CivitAI Base Model '{civit_base}' to a WanGP Architecture. Manual download required."

        ckpt_dir = target_dir if target_dir else os.path.abspath("ckpts")
        os.makedirs(ckpt_dir, exist_ok=True)

        try:
            r = requests.get(download_url, headers=self.get_headers(api_key), stream=True)
            r.raise_for_status()
            
            _, file_info = self.find_version_file(model_data, download_url)
            ckpt_path = self.resolve_save_path(ckpt_dir, save_name, model_data, selected_version, file_info)
            fname = os.path.basename(ckpt_path)

            with open(ckpt_path, 'wb') as f:
                for chunk in r.iter_content(1024*1024): 
                    if chunk: f.write(chunk)
                    
        except Exception as e:
            return f"Error downloading checkpoint: {e}"

        safe_name = "".join([c for c in model_data.get('name', 'Unknown') if c.isalnum() or c in (' ', '-', '_')]).strip()
        filename = safe_name.replace(" ", "_") + ".json"
        save_path = os.path.join(self.finetunes_root, filename)
        
        trained_words = selected_version.get('trainedWords', []) if selected_version else []
        prompt_str = ", ".join(trained_words) if trained_words else ""
        description = f"Imported from CivitAI. Base: {civit_base}. {model_data.get('description', '')[:200]}..."
        
        finetune_data = {
            "settings_version": 2.41,
            "prompt": prompt_str,
            "model": {
                "name": model_data.get('name', 'Unknown'),
                "architecture": wangp_arch,
                "description": description,
                "URLs": [fname],
                "auto_quantize": True
            }
        }
        
        try:
            with open(save_path, 'w', encoding='utf-8') as f: json.dump(finetune_data, f, indent=4)
            mid = model_data.get('id')
            if mid and model_data.get('images'): self.download_preview_image(model_data['images'][0]['url'], mid)
            return f"Downloaded checkpoint to {ckpt_path} and created Finetune Definition: {filename}. Restart WanGP to see it."
        except Exception as e: return f"Error creating finetune definition: {e}"

    def bridge_manager_to_browser(self, mid):
        if not mid: return gr.update(), gr.update(), gr.update()
        return gr.Tabs(selected="plugin_civitai_browser_tab"), str(mid), None

    def on_tab_select(self, state):
        if not self.category_dropdown.choices:
            _, category_update, lora_list_update = self.force_refresh(state, None, None)
            return gr.update(value=True), category_update, lora_list_update
        return gr.update(value=True), gr.update(), gr.update()

    def discover_lora_root(self, state):
        try: 
            d = self.get_lora_dir(self.get_state_model_type(state))
            if d and os.path.isdir(d): return os.path.dirname(d)
        except: pass
        return "loras"

    def build_category_map(self):
        folder_to_models = {}
        if hasattr(self, 'model_types') and self.model_types:
            for mtype in self.model_types:
                try:
                    path = self.get_lora_dir(mtype)
                    if path:
                        folder = os.path.basename(path)
                        dummy = [""]
                        pname = self.get_model_name(mtype, dummy)
                        if folder not in folder_to_models: folder_to_models[folder] = []
                        if pname not in folder_to_models[folder]: folder_to_models[folder].append(pname)
                except: continue
        dmap = {}
        for f, ms in folder_to_models.items():
            if not ms: dmap[f] = f
            else:
                mstr = ", ".join(ms[:2]) + (", ..." if len(ms)>2 else "")
                dmap[f] = f"{f} ({mstr})"
        return dmap

    # ---------- LoRA Manager: single-LoRA details & apply to generator ----------

    @staticmethod
    def html_to_text(html_text):
        """CivitAI descriptions are HTML; turn them into readable plain text for the description box."""
        if not html_text: return ""
        t = re.sub(r"(?is)<(script|style).*?</\1>", "", str(html_text))
        t = re.sub(r"(?i)<br\s*/?>", "\n", t)
        t = re.sub(r"(?i)</(p|div|h[1-6]|li|tr|blockquote)>", "\n", t)
        t = re.sub(r"(?i)<li[^>]*>", "• ", t)
        t = html_lib.unescape(re.sub(r"<[^>]+>", "", t))
        t = re.sub(r"[ \t]+\n", "\n", t)
        return re.sub(r"\n{3,}", "\n\n", t).strip()

    def read_lora_metadata(self, full_path):
        json_path = self.get_civitai_json_path(full_path)
        if os.path.exists(json_path):
            try:
                with open(json_path, 'r', encoding='utf-8') as f: return json.load(f)
            except Exception: pass
        return None

    def lora_title(self, full_path, meta=None):
        meta = meta if meta is not None else self.read_lora_metadata(full_path)
        name = ((meta or {}).get('model') or {}).get('name')
        return name or os.path.splitext(os.path.basename(full_path))[0]

    def ensure_model_details(self, full_path, meta, key=""):
        """The by-hash metadata has no model description; fetch it once from /models/<id> and cache it in the JSON."""
        model = meta.setdefault('model', {})
        if 'description' in model or not meta.get('modelId'): return meta
        try:
            r = requests.get(f"{REST_URL}/{meta['modelId']}", headers=self.get_headers(key), timeout=20)
            if r.status_code == 200:
                d = r.json()
                model.update({'description': d.get('description') or "", 'nsfw': d.get('nsfw'),
                              'nsfwLevel': d.get('nsfwLevel'), 'tags': d.get('tags') or [],
                              'name': model.get('name') or d.get('name'), 'type': model.get('type') or d.get('type')})
                with open(self.get_civitai_json_path(full_path), 'w', encoding='utf-8') as f: json.dump(meta, f, indent=4)
        except Exception as e:
            print(f"[LoRA Manager] Could not fetch model description: {e}")
        return meta

    def _details_result(self, rel, full_path, meta, status=""):
        model = (meta or {}).get('model') or {}
        title = self.lora_title(full_path, meta)
        model_id = (meta or {}).get('modelId')
        default_triggers = ", ".join(w.strip() for w in ((meta or {}).get('trainedWords') or []) if w and w.strip())
        lset = self.read_lset_data(full_path)
        saved = lset.get("prompt")
        saved = ", ".join(saved) if isinstance(saved, list) else (saved or "")
        triggers = saved if saved.strip() else default_triggers
        mult = str(lset.get("loras_mult") or "1.0").strip() or "1.0"

        if meta:
            nsfw = self.is_nsfw_model({'nsfw': model.get('nsfw'), 'nsfwLevel': model.get('nsfwLevel'), 'tags': model.get('tags')})
            url = f"{self.civitai_site(nsfw)}/models/{model_id}" if model_id else ""
            if meta.get('id') and url: url += f"?modelVersionId={meta['id']}"
            title_html = html_lib.escape(title)
            if url:
                title_html = (f"<a href='{url}' target='_blank' rel='noopener noreferrer' title='Open on CivitAI' "
                              f"style='color:inherit; text-decoration:none;'>{title_html} <span style='font-size:0.6em;'>↗</span></a>")
            sub = " · ".join(html_lib.escape(str(x)) for x in [meta.get('name') and f"Version: {meta.get('name')}",
                                                                meta.get('baseModel') and f"Base: {meta.get('baseModel')}"] if x)
            desc = self.html_to_text(model.get('description')) or self.html_to_text(meta.get('description')) or "No description on CivitAI."
        else:
            title_html, sub = html_lib.escape(title), ""
            desc = "No CivitAI info for this file yet. Click “Fetch / Update CivitAI Info” to look it up by its hash."
        header = (f"<div style='margin-bottom:4px'><h2 style='margin:0 0 4px; line-height:1.25'>{title_html}</h2>"
                  f"<div style='opacity:0.75; font-size:0.9em'>{sub + ' · ' if sub else ''}File: {html_lib.escape(rel)}</div></div>")
        return [rel, gr.update(visible=False), gr.update(visible=True), header, desc, triggers, default_triggers, mult,
                model_id, gr.update(interactive=bool(model_id)), status]

    def show_lora_details(self, state, rel, auto_fetch, key):
        rel = (rel or "").strip()
        if not rel:
            return ["", gr.update(visible=True), gr.update(visible=False)] + [gr.update()] * 8
        self.lora_root = self.discover_lora_root(state)
        full_path = os.path.join(self.lora_root, rel)
        meta = self.read_lora_metadata(full_path)
        status = ""
        if meta is None and auto_fetch:
            ok, msg = self._fetch_and_process_single_lora(full_path)
            meta = self.read_lora_metadata(full_path)
            status = "" if ok else f"⚠️ CivitAI lookup failed: {msg}"
        if meta: meta = self.ensure_model_details(full_path, meta, key)
        return self._details_result(rel, full_path, meta, status)

    def refetch_lora_details(self, state, rel, key):
        if not rel: return ["", gr.update(), gr.update()] + [gr.update()] * 8
        self.lora_root = self.discover_lora_root(state)
        full_path = os.path.join(self.lora_root, rel)
        ok, msg = self._fetch_and_process_single_lora(full_path)
        meta = self.read_lora_metadata(full_path)
        if meta:
            meta.get('model', {}).pop('description', None)   # force a fresh description
            meta = self.ensure_model_details(full_path, meta, key)
        return self._details_result(rel, full_path, meta, "✅ CivitAI info updated." if ok else f"⚠️ CivitAI lookup failed: {msg}")

    def save_lora_triggers(self, state, rel, triggers):
        if not rel: return
        full_path = os.path.join(self.discover_lora_root(state), rel)
        if os.path.exists(full_path): self.write_lset(full_path, (triggers or "").strip())

    @staticmethod
    def append_triggers_to_prompt(prompt, triggers):
        """Add trigger words to the end of every prompt line (WanGP treats each line as its own prompt),
        skipping '#' comment lines and lines that already contain them."""
        triggers = (triggers or "").strip().strip(",").strip()
        if not triggers: return prompt or ""
        if not (prompt or "").strip(): return triggers
        out = []
        for line in prompt.split("\n"):
            body = line.rstrip()
            if body.strip() and not body.lstrip().startswith("#") and triggers.lower() not in body.lower():
                body = f"{body.rstrip(',').rstrip()}, {triggers}"
            out.append(body)
        return "\n".join(out)

    @staticmethod
    def remove_triggers_from_prompt(prompt, triggers):
        """Undo append_triggers_to_prompt for one set of trigger words (used when a LoRA is re-applied)."""
        triggers = (triggers or "").strip().strip(",").strip()
        if not triggers or not prompt: return prompt or ""
        pattern = re.compile(r"(?:,\s*)?" + re.escape(triggers) + r"(?=\s*(?:,|$))", re.IGNORECASE)
        out = []
        for line in prompt.split("\n"):
            if line.strip() and not line.lstrip().startswith("#"):
                line = pattern.sub("", line)
                line = re.sub(r"^\s*,\s*", "", line)            # trigger words were the whole line
                line = re.sub(r",\s*,", ",", line).rstrip()
            out.append(line)
        return "\n".join(out)

    def sync_from_generator(self, notify, state, applied, prompt, loras, *rest):
        """Read the LoRAs and multipliers currently set in the generator and show them in the list.
        LoRAs not applied from this tab (or whose trigger words are no longer in the prompt) show '-'."""
        mults = rest[0] if self.loras_multipliers is not None and rest else ""
        loras = list(loras or [])
        kept = {}
        for value, rec in (applied or {}).items():
            if value not in loras: continue                      # removed in the generator: forget it
            trig = (rec or {}).get("triggers") or ""
            if trig and trig.lower() not in (prompt or "").lower(): trig = ""
            kept[value] = dict(rec, triggers=trig)
        n = len(loras)
        if notify: gr.Info(f"Synced {n} LoRA{'s' if n != 1 else ''} from the generator.")
        return kept, self.render_applied_list(state, loras, mults, kept)

    def render_applied_list(self, state, loras, mults, applied):
        """Simple reference list of the LoRAs currently in the generator (as of the last apply)."""
        loras = list(loras or [])
        if not loras:
            return "<div style='opacity:0.7'>No LoRAs in the generator yet. Select one in the library and apply it.</div>"
        try: model_dir = self.get_lora_dir(self.get_state_model_type(state))
        except Exception: model_dir = None
        custom = bool(mults) and ("|" in mults or "#" in mults)
        tokens = [] if custom else (mults or "").split()
        rows = ""
        for i, value in enumerate(loras):
            rec = (applied or {}).get(value) or {}
            title = rec.get("title")
            if not title and model_dir:
                title = self.lora_title(os.path.join(model_dir, value))
            mult = "see generator" if custom else (tokens[i] if i < len(tokens) else "1")
            trig = rec.get("triggers") or "—"
            rows += (f"<tr style='border-top:1px solid rgba(128,128,128,0.25)'><td style='opacity:0.6; padding:4px 6px'>{i + 1}</td>"
                     f"<td style='padding:4px 6px'><b>{html_lib.escape(title or value)}</b>"
                     f"<div style='opacity:0.6; font-size:0.85em'>{html_lib.escape(value)}</div></td>"
                     f"<td style='padding:4px 6px'>{html_lib.escape(mult)}</td><td style='padding:4px 6px'>{html_lib.escape(trig)}</td></tr>")
        return ("<table style='width:100%; border-collapse:collapse; font-size:0.92em'>"
                "<thead><tr style='text-align:left; opacity:0.75'><th style='padding:4px 6px'>#</th><th style='padding:4px 6px'>LoRA</th>"
                "<th style='padding:4px 6px'>Multiplier</th><th style='padding:4px 6px'>Trigger words added</th></tr></thead><tbody>"
                + rows + "</tbody></table>")

    def apply_lora_to_generator(self, switch_tab, state, rel, use_triggers, triggers, use_mult, mult, applied,
                                prompt, loras, *rest):
        """Add the selected LoRA to the generator, or update it in place if it is already there.
        Outputs: prompt, loras, [multipliers], main_tabs, status, applied-record, applied-list."""
        has_mult_box = self.loras_multipliers is not None
        mults = rest[0] if has_mult_box and rest else None
        applied = dict(applied or {})
        n_head = 3 if has_mult_box else 2
        def fail(msg):
            gr.Warning(msg)
            return [gr.update()] * (n_head + 1) + [f"⚠️ {msg}", gr.update(), gr.update()]

        if not rel: return fail("Select a LoRA in the library first.")
        full_path = os.path.join(self.discover_lora_root(state), rel)
        try:
            model_lora_dir = os.path.abspath(self.get_lora_dir(self.get_state_model_type(state)))
            lora_value = os.path.relpath(os.path.abspath(full_path), model_lora_dir)
        except Exception:
            lora_value = ".."
        if lora_value.startswith(".."):
            folder = os.path.basename(os.path.dirname(os.path.abspath(full_path)))
            return fail(f"This LoRA is in the '{folder}' folder, which the model selected in the generator doesn't use. "
                        f"Switch the generator to a matching model first.")
        lora_value = lora_value.replace("\\", "/")

        mult = (mult or "").strip() or "1.0"
        if use_mult and not re.fullmatch(r"[0-9.;,\-]+", mult):
            return fail(f"LoRA multiplier '{mult}' isn't valid. Use a number like 0.8, or WanGP's 0.8;0.5 phase format.")

        loras = list(loras or [])
        updating = lora_value in loras
        if updating:
            idx = loras.index(lora_value)
        else:
            loras.append(lora_value); idx = len(loras) - 1

        notes = []
        new_mults = mults
        mult_applied = False
        if has_mult_box and use_mult:
            text = mults or ""
            if "|" in text or any(l.lstrip().startswith("#") for l in text.splitlines()):
                notes.append("multiplier not set (your multipliers use '|' or comments - please edit them by hand)")
            else:
                tokens = text.split()
                tokens += ["1"] * (len(loras) - len(tokens))
                tokens[idx] = mult
                new_mults = " ".join(tokens)
                mult_applied = True

        # Re-applying replaces this LoRA's earlier trigger words instead of adding a second copy.
        triggers = (triggers or "").strip()
        new_prompt = prompt or ""
        previous = (applied.get(lora_value) or {}).get("triggers") or ""
        if updating and previous and previous != (triggers if use_triggers else ""):
            new_prompt = self.remove_triggers_from_prompt(new_prompt, previous)
        if use_triggers and triggers:
            new_prompt = self.append_triggers_to_prompt(new_prompt, triggers)
        elif use_triggers:
            notes.append("no trigger words to add")

        # Remember this LoRA's trigger words and multiplier (WanGP .lset preset format).
        self.write_lset(full_path, triggers, loras_mult=mult if use_mult else None)

        title = self.lora_title(full_path)
        applied[lora_value] = {"title": title, "triggers": triggers if use_triggers else ""}
        verb = "Updated" if updating else "Added"
        done = f"{verb} '{title}'" + (f" (x{mult})" if mult_applied else "") + \
               (" with its trigger words" if use_triggers and triggers else "") + \
               (" in the generator." if updating else " to the generator.")
        if notes: done += " Note: " + "; ".join(notes) + "."
        gr.Info(done)

        tab_update = gr.update()
        if switch_tab:
            goto = getattr(self, "goto_media_tab", None) or getattr(self, "goto_video_tab", None)
            try: tab_update = goto(state) if goto else gr.update()
            except Exception as e:
                print(f"[LoRA Manager] Could not switch to the generator tab: {e}")
        outs = [new_prompt, loras] + ([new_mults] if has_mult_box else [])
        applied_html = self.render_applied_list(state, loras, new_mults, applied)
        return outs + [tab_update, f"✅ {done}", applied, applied_html]

# Wrap UI builders and event handlers so every call, its duration and any traceback is logged.
for _name in [
    "load_civitai_enums", "create_manager_ui", "create_browser_ui", "on_tab_select",
    "force_refresh", "render_lora_grid", "batch_update_metadata",
    "run_search", "next_page", "prev_page", "fetch_page",
    "on_select_model", "update_version_files", "suggest_save_name", "download_model", "create_finetune_definition",
    "bridge_manager_to_browser", "show_lora_details", "refetch_lora_details", "save_lora_triggers",
    "apply_lora_to_generator", "sync_from_generator",
    "filter_base_choices", "select_base_matches",
]:
    setattr(LoraManagerPlugin, _name, _logged(getattr(LoraManagerPlugin, _name)))

