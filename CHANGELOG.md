# Changelog

## 2.6.0

### CivitAI Browser

- **Downloads keep their names.** Files were sometimes saved as `Lora.safetensors`, and each new download replaced the last one. Files are now named from the CivitAI API. If that name is generic, the model and version names are used instead. A **Save As** box lets you rename a file before downloading, and an existing file is never overwritten: a `_1`, `_2` suffix is added. To rename LoRAs already saved as `Lora.safetensors`, run `tools/fix_lora_names.py` once (see the comment at the top of that script).
- **Live base model list.** Base models and model types are fetched from the CivitAI API (`/api/v1/enums`) each time WanGP starts. If CivitAI can't be reached, the last fetched list (`civitai_enums_cache.json`) is used, then a built-in list of current major models.
- **Searchable base models.** A "Find Base Models" box filters the list as you type. "Select all matches" and "Clear selection" make multi-model filters quick.
- **Simpler, more reliable search.**
  - One search box accepts keywords, `@username`, a model ID or a CivitAI model URL.
  - Pressing Enter searches.
  - The Period filter applies only when browsing without a search term. CivitAI returned empty or partial results when it was combined with a text search, so it is now greyed out while you type a query.
- **Manual pagination.** Prev / Next buttons above and below the results replace infinite scroll, with a choice of 20, 40, 60 or 100 results per page.
- **Hide Paid** checkbox, which uses CivitAI's own filter. Paid models show a **$** badge in results and in the details view.
- **Links to CivitAI.**
  - The model title in the details view opens the model page.
  - The creator name opens their profile.
  - Each sample image or video has a "View on CivitAI ↗" link to its post, so you can read generation settings and comments. If a sample has no image ID, the link falls back to the model page.
- **NSFW-aware links.** Links to NSFW models and images go to civitai.red. Everything else goes to civitai.com.
- Search settings (sort, period, NSFW, Hide Paid, types, base models, page size) are remembered between sessions.

### LoRA Manager

- **Library shows real titles.** Thumbnails are labelled with the LoRA's CivitAI title instead of its file name. Category folders are listed recursively.
- **Single selection.** Clicking a LoRA opens it in a new details pane.
- **New details pane:**
  - Title, a scrollable description, and buttons to fetch or update CivitAI info or open the model in the CivitAI Browser.
  - **Trigger Words**: editable and saved to the LoRA's `.lset` file, with "Reset to default" and "Copy to Clipboard".
  - **LoRA Multiplier**: default 1.0, saved to the `.lset` file. It accepts WanGP formats such as `0.8;0.5`.
  - Checkboxes choose whether trigger words and the multiplier are applied.
- **Apply to the generator** with "Apply and Switch to Generator" or "Apply and Stay Here".
  - Trigger words are added to the end of each prompt line.
  - The LoRA and its multiplier are added to the generator's LoRA settings.
  - Applying a LoRA that is already in the generator updates it in place instead of adding a duplicate. Its earlier trigger words are replaced.
- **"LoRAs in the generator" list.** Shows the generator's current LoRAs, multipliers and the trigger words added from this tab.
  - It is filled the first time the tab is opened.
  - "Sync from Generator" refreshes it after changes made in the generator.
- A quick-start guide at the top of the pane, and a reminder to check prompts that use a strict format (for example MiniMax).

### Fixes

- The plugin's JavaScript can no longer break other plugins. WanGP joins all plugin scripts with plain line breaks, and a missing semicolon at the end of this plugin's script made the next one fail when it began with `(`. That stopped the top bar and other plugins from loading on some installs.
- "Send to generator" works on WanGP v20 (`goto_media_tab` replaces the removed `goto_video_tab`).
- After a page refresh, the API key and other Settings fields show the saved values, instead of the values from when WanGP started.
- Fixed a crash in "Update Metadata" for a single category (`files_to_process` was undefined), and a missing `traceback` import.

### Other

- Optional debug logging: set the environment variable `LORA_MANAGER_DEBUG=1` before starting WanGP. API keys are never logged.
- Added `.gitignore` for `settings.json` (which holds the API key), the enums cache and Python bytecode.

## 2.5.5

- Previous release by Tophness.
