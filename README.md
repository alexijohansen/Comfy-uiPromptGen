# comfyui-promptgen

Custom nodes for [ComfyUI](https://github.com/comfyanonymous/ComfyUI) that build random prompts from your own lists of text snippets. You can also have a local LLM rewrite the prompts through [Ollama](https://ollama.com), save the prompts and the generation settings as text files, and later load those files back in to make an image for each one. There are also video nodes: a batch video loader, a high quality Save Video, nodes that turn mono videos and photos into 180° 3D (VR180) using a depth map, and nodes that turn VR180 videos and photos back into flat ones, with depth worked out from the two eyes.

All nodes are in the **PromptGen** category of the node menu, the video nodes in **PromptGen/video**.

| Node | What it does |
|---|---|
| [PromptGen Line List](#promptgen-line-list) | A list of entries, one per line |
| [PromptGen Template](#promptgen-template) | Fills `{1}`, `{2}`, ... in a template with random lines from the lists |
| [PromptGen Ollama Rewrite](#promptgen-ollama-rewrite) | Lets an Ollama model rewrite a prompt using your instruction |
| [PromptGen Show / Save Text](#promptgen-show--save-text) | Shows text on the node and can save it as a `.txt` file |
| [PromptGen Counter](#promptgen-counter) | A number that goes up with every run, plus a padded name like `prompt_0001` |
| [PromptGen Random Float](#promptgen-random-float) | A random number between min and max, for example for the KSampler's `cfg` |
| [PromptGen Batch Text Loader](#promptgen-batch-text-loader) | Loads the next `.txt` file from a folder on every run |
| [PromptGen Batch Image Loader](#promptgen-batch-image-loader) | Loads the next image from a folder on every run |
| [PromptGen Random Image Loader](#promptgen-random-image-loader) | Loads a random image from a folder on every run, each image once before any repeats |
| [PromptGen Save Settings](#promptgen-save-settings) | Saves the prompts, KSampler settings, seed, model, LoRAs and resolution as a `.json` file |
| [PromptGen Load Settings](#promptgen-load-settings) | Loads a saved settings `.json` back: prompts, seed, steps, cfg, sampler, scheduler, size, one file or the whole folder |
| [PromptGen Get Setting](#promptgen-get-setting) | Reads any one value from a settings `.json` by key, for example `loras.0.name` |
| [PromptGen Batch Video Loader](#promptgen-batch-video-loader) | Loads the next video (frames, fps, audio) from a folder on every run |
| [PromptGen Video List Loader](#promptgen-video-list-loader) | Loads the next video from a list you type (one path per line) on every run, with a large trim editor for exact in/out frames |
| [PromptGen Join Videos](#promptgen-join-videos) | Collects the clip saved on each run and joins them all into one video after the last one |
| [PromptGen Depth to VR180 Stereo](#promptgen-depth-to-vr180-stereo) | Turns a mono video plus depth into 180° side-by-side stereo |
| [PromptGen VR180 Advanced Settings](#promptgen-vr180-advanced-settings) | Optional: the stereo settings you rarely need |
| [PromptGen Save VR180 Video](#promptgen-save-vr180-video) | Renders and saves the stereo video as `<name>_180_LR.mp4` with audio and VR180 metadata |
| [PromptGen Save Video (High Quality)](#promptgen-save-video-high-quality) | Save Video with H.264/H.265 quality settings, 10-bit, and high quality or lossless audio |
| [PromptGen Save VR180 Image](#promptgen-save-vr180-image) | Renders and saves the stereo picture as a `<name>_180_LR.png` / `.jpg` 3D photo |
| [PromptGen VR180 to Flat](#promptgen-vr180-to-flat) | Turns a VR180 photo (or frames) into a flat picture of one eye, plus depth from the two eyes |
| [PromptGen Batch VR180 Video to Flat](#promptgen-batch-vr180-video-to-flat) | Loads the next VR180 video from a folder and turns it into a flat video of one eye, plus depth |

## Installation

1. Clone or copy this repository into `ComfyUI/custom_nodes/`:
   ```
   cd ComfyUI/custom_nodes
   git clone <this repository's URL> comfyui-promptgen
   ```
2. Restart ComfyUI and refresh the browser page.

You don't need any extra Python packages. The video nodes use PyTorch and PyAV, which come with ComfyUI. The Ollama node needs [Ollama](https://ollama.com) running, by default at `http://localhost:11434`, with at least one model pulled (for example `ollama pull llama3.1`).

None of the nodes keep their own state on disk. Counters live in the workflow and in memory. The only files written are the `.txt`, `.json` and video files you ask the save nodes to write, and they always go inside ComfyUI's `output` folder.

---

## Nodes

### PromptGen Line List

A text box where every line is one entry. Connect it to a numbered input on **PromptGen Template**.

| Input | Type | Description |
|---|---|---|
| `text` | STRING (multiline) | One entry per line. Empty lines and lines starting with `#` are ignored. |

| Output | Type | Description |
|---|---|---|
| `list` | STRING | The text as it is. The Template node picks the random line. |

Any other node that outputs a STRING can be used as a list too.

### PromptGen Template

Write a prompt with numbered tags, for example `The {1} sat on the {2}`, and connect a list to each numbered input. On every run, each `{N}` is replaced with a random line from the list connected to input `N`.

The inputs grow by themselves: when you connect the last free input, a new one appears.

| Input | Type | Description |
|---|---|---|
| `template` | STRING (multiline) | Your prompt, with `{1}`, `{2}`, ... where random entries should go. |
| `seed` | INT | Controls the random picks. Set the control to *randomize* for new picks every run, or *fixed* to repeat the same prompt. |
| `pick_mode` | list | **random** (the default): any line can come up on any run. **no repeats**: each list works like a shuffled deck. Every line is used once, in random order, before any line comes again. When all lines have been used, it reshuffles by itself, so over many runs every line is used equally often. |
| `1`, `2`, ... | STRING | The lists, one per tag number. |

| Output | Type | Description |
|---|---|---|
| `prompt` | STRING | The finished prompt. Connect it to a CLIP Text Encode `text` input, or to Ollama Rewrite. |

Notes:
- If the same tag appears more than once (`{1} ... {1}`), every copy gets the same pick.
- With **no repeats**, each numbered input keeps its own deck, also in a batch. Editing a list (adding, removing or changing a line) starts a fresh deck. The decks are kept in memory only, so they start fresh when ComfyUI restarts.
- A tag with no list connected, or with an empty list, is left as it is (for example `{3}`), and a warning is printed in the console.

### PromptGen Ollama Rewrite

Sends a prompt to a local Ollama model, with your instruction as the system prompt, and outputs the reply.

| Input | Type | Description |
|---|---|---|
| `prompt` | STRING | The text to rewrite, for example from the Template node. |
| `instruction` | STRING (multiline) | What the model should do with it. |
| `model` | list | The models installed in Ollama. Press **R** in ComfyUI to refresh the list after pulling a new model. |
| `ollama_url` | STRING | Ollama's address. Default `http://localhost:11434`. |
| `temperature` | FLOAT | 0 to 2. Higher values give more varied rewrites. Default 0.7. |
| `seed` | INT | Passed to the model. Changing it gives a new rewrite for the same prompt. Not every model gives the same output for the same seed. |
| `thinking` | BOOLEAN | Off by default: the model is asked not to "think" first. This makes it faster and keeps the reasoning out of the output. Turn it on only for models where you want that. |
| `keep_model_loaded` | BOOLEAN | Off by default: Ollama unloads the model right after each rewrite, so its video memory is free again for ComfyUI's own models. Turn it on to keep the model loaded for 5 minutes, which makes the next rewrite faster but leaves less memory for image generation. |

| Output | Type | Description |
|---|---|---|
| `text` | STRING | The rewritten prompt. Any thinking sections (`<think>…</think>` or `<|channel>…<channel|>`) are removed. |

Notes:
- The `model` list is read from `http://localhost:11434` when ComfyUI loads the node list. If Ollama wasn't running then, the list shows *"(no models found - is Ollama running?)"*. Start Ollama and press **R**.
- A rewrite is capped at about 2048 tokens, so a model that keeps talking can't fill up memory.
- Example instruction for a style template:
  ```
  You write prompts for an image generator. Turn the user's short idea into one detailed
  paragraph in the same style, structure and length as the example below. Keep the user's
  subject, invent fitting details for pose, expression, clothing, setting, lighting,
  background and colours. Reply with the finished prompt only: one paragraph, no title,
  no quotes, no lists, no explanation.

  Example of the style:
  A 2d european comicbook illustration with clearly recognizable lineart of ...
  ```

### PromptGen Show / Save Text

Shows the incoming text on the node, passes it on, and can save it as a `.txt` file in ComfyUI's `output` folder. After each run the node also shows which file it saved to.

| Input | Type | Description |
|---|---|---|
| `text` | STRING | The text to show or save. |
| `save_to_file` | BOOLEAN | Turn on to write a `.txt` file. Off by default. |
| `filename_prefix` | STRING | Where to save and how to start the name. Default `promptgen/text`. |
| `filename` (optional) | STRING | A name to use, for example the `name` output of **PromptGen Counter**. |

| Output | Type | Description |
|---|---|---|
| `text` | STRING | The same text, passed through. |

How the file name is made:
- **Without `filename`:** `filename_prefix` plus the next free number. `promptgen/text` saves as `output/promptgen/text_00001.txt`, then `text_00002.txt`, and so on. A prefix ending in `/` is a folder: `promptgen/` saves as `output/promptgen/text_00001.txt` (Save Settings: `settings_00001.json`).
- **With `filename`:** the parts are put together in this order: the folder from `filename` (outermost), then the folder from `filename_prefix`, then the prefix's name part and the file name joined with `_`, then `.txt`. A prefix ending in `/` is a folder only.

  | `filename` (e.g. from the Counter) | `filename_prefix` | Saved as (inside `output/`) |
  |---|---|---|
  | `ArtemyFantasy/prompt_0001` | `before/` | `ArtemyFantasy/before/prompt_0001.txt` |
  | `ArtemyFantasy/prompt_0001` | `before/rewrite` | `ArtemyFantasy/before/rewrite_prompt_0001.txt` |
  | `prompt_0001` | `promptgen/before` | `promptgen/before_prompt_0001.txt` |
  | `prompt_0001` | `promptgen/` | `promptgen/prompt_0001.txt` |

  So a Counter prefix like `ArtemyFantasy/prompt` puts a whole run in its own project folder, and each save node picks its subfolder inside it.
- Repeated separators such as `__`, `--` or `_-` become a single one, and separators at the start or end of a name are removed.
- Existing files are never overwritten. If a name is taken, `_2`, `_3`, ... is added.
- Paths outside the `output` folder are refused.

Using two save nodes with different prefixes, for example `before/` and `after/`, lets one Counter name both the original prompt and the rewritten prompt without the files clashing.

### PromptGen Counter

Gives every run its own number, for numbered file names.

| Input | Type | Description |
|---|---|---|
| `prefix` | STRING | Text in front of the number. Default `prompt`. |
| `digits` | INT | How many digits the number is padded to: `4` gives `0001`. Default 4. |
| `current_number` | INT | The number to use next. Type a number to jump to it. |
| `auto_increment` | BOOLEAN | On (the default): the number goes up by 1 on every run, also when you queue a batch of runs at once. Off: the same number every run. |
| `queue_from` / `queue_to` | INT | The range the **Queue range** button queues, both included. Defaults 1 and 10. |

| Output | Type | Description |
|---|---|---|
| `number` | INT | The number for this run. |
| `name` | STRING | `prefix_` plus the padded number, for example `prompt_0001`. Connect it to a save node's `filename` input. |

Notes:
- The count is kept in the workflow (the `current_number` field) and in memory, never in a file. After you restart ComfyUI, counting continues from the number shown in the field.
- Queueing a batch of 5 gives 1, 2, 3, 4, 5.

**Queue range button:** queues one run for every number from `queue_from` to `queue_to`, for example 5 to 12 queues 8 runs numbered 5, 6, ... 12. Each run is sent with its own number, so the rest of the workflow is taken as it is when you click, and seeds set to randomize still change on every run, like a normal batch. You can change settings and click again to queue a second range behind the first: the two don't mix. With `auto_increment` on, `current_number` shows `queue_to + 1` afterwards, so a plain Run carries on from there. With it off, `current_number` is left as it is.

### PromptGen Random Float

Gives a random number between `min` and `max`. Made for the KSampler's `cfg`: right-click the KSampler, convert `cfg` to an input (in newer ComfyUI versions just drag onto the `cfg` field), and connect `value` to it.

| Input | Type | Description |
|---|---|---|
| `min` | FLOAT | The lowest value. Default 4.0. |
| `max` | FLOAT | The highest value. Default 8.0. If `min` is bigger than `max` they are swapped. |
| `step` | FLOAT | Round to multiples of this, counted from `min`. With 4.0 to 8.0 and step 0.5 you get one of 4.0, 4.5, ... 8.0, each equally likely. 0 means any value (rounded to 6 decimals). Default 0.1. |
| `seed` | INT | Decides the number: the same seed with the same min, max and step always gives the same number. Leave *control after generate* on `randomize` for a new number every run, or set it to `fixed` to repeat one. |

| Output | Type | Description |
|---|---|---|
| `value` | FLOAT | The number. |
| `text` | STRING | The same number as text, for example for a file name or a Template input. |

Notes:
- The node shows the last number it gave.
- **PromptGen Save Settings** records the number that was actually used, for example `"cfg": 6.5`, not a link to this node.

### PromptGen Batch Text Loader

Loads one `.txt` file from a folder on each run, so you can make one image per saved prompt.

| Input | Type | Description |
|---|---|---|
| `folder` | STRING | A full path such as `C:\prompts`, or a folder inside ComfyUI's `output` folder such as `promptgen/after`. Default `promptgen`. |
| `index` | INT | Which file to load. `0` is the first file. Files are sorted by name. |
| `auto_increment` | BOOLEAN | On (the default): `index` goes up by 1 on every run, so each run loads the next file. Off: the same file every run. |
| `when_done` | list | What happens after the last file. **stop**: the run stops with a message saying all files are done. **start over**: it goes back to the first file. |

| Output | Type | Description |
|---|---|---|
| `text` | STRING | The contents of the file. |
| `name` | STRING | The file name without `.txt`, for example `prompt_0001`. Useful as the `filename` for the image or settings you save. |
| `index` | INT | The index of the file that was loaded. |
| `total` | INT | How many `.txt` files are in the folder. |

**Queue all files button:** counts the files left in the folder, from `index` to the end, and queues exactly that many runs. One click processes the whole folder.

Only `.txt` files directly in the folder are used, not files in subfolders.

### PromptGen Batch Image Loader

Works like the Batch Text Loader, but for images. Each run loads the next image from a folder, for example to upscale, caption or img2img a whole folder.

| Input | Type | Description |
|---|---|---|
| `folder` | STRING | A full path such as `D:\renders`, or a folder inside ComfyUI's `output` folder such as `ArtemyFantasy/images`. Empty means the `output` folder itself. |
| `index` | INT | Which image to load. `0` is the first image. Images are sorted by name. |
| `auto_increment` | BOOLEAN | On (the default): `index` goes up by 1 on every run, so each run loads the next image. Off: the same image every run. |
| `when_done` | list | What happens after the last image. **stop**: the run stops with a message saying all images are done. **start over**: it goes back to the first image. |
| `random_order` | BOOLEAN | Off (the default): images in name order. On: images in a shuffled order. Every image still comes exactly once per pass through the folder, so nothing is repeated or skipped. With **start over**, each new pass gets a new order. |
| `random_seed` | INT | Picks the shuffled order. The same seed always gives the same order; change it to get a different one. |
| `queue_from` / `queue_to` | INT | The range of indexes the **Queue range** button queues, both included. `0` is the first image, like `index`. |

| Output | Type | Description |
|---|---|---|
| `image` | IMAGE | The image, the same as Load Image gives (EXIF rotation applied). |
| `mask` | MASK | From the image's transparency, 1 where it is transparent. A small 64x64 mask of zeros for images without transparency, like ComfyUI's Load Image. |
| `name` | STRING | The file name without extension, for example `prompt_0001`. Useful as the `filename` for what you save. |
| `index` | INT | How far into the folder this run is (0, 1, 2 ...). With `random_order` this counts runs, not the image's place in name order. |
| `total` | INT | How many images are in the folder. |

**Queue all images button:** counts the images left in the folder, from `index` to the end, and queues exactly that many runs.

**Queue range button:** queues one run for every index from `queue_from` to `queue_to`, for example 10 to 19 queues the 11th to the 20th image. Each run loads exactly its own image. With **stop**, a range past the last image is cut off at the end of the folder. Afterwards `index` shows `queue_to + 1`, so **Queue all images** carries on from there. With `random_order` on, the indexes refer to places in the shuffled order.

Supported files: `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.gif` (first frame), `.tif` and `.tiff`, directly in the folder (not in subfolders).

### PromptGen Random Image Loader

Loads a random image from a folder every time you queue, for example a random reference picture for img2img or IPAdapter. With `no_repeats` on (the default), every image in the folder is used once before any image comes again; then a new round starts and all images are back in play. Set the seed's **control after generate** to **randomize** so every round comes in a different order.

| Input | Type | Description |
|---|---|---|
| `folder` | STRING | A full path such as `D:\renders`, or a folder inside ComfyUI's `output` folder. Empty means the `output` folder itself. |
| `seed` | INT | Picks the image. With `no_repeats` off, the same seed and the same files always give the same image, so **fixed** reproduces a run. |
| `no_repeats` | BOOLEAN | On (the default): the node remembers which images it already used and picks only from the rest, until every image was used once. The node then shows for example `(4 of 10 used this round)`. The node runs on every Queue, even with a fixed seed. Images you add or remove are picked up. The memory is cleared when ComfyUI restarts or `folder` changes. Off: every run is an independent random pick, so images can repeat. |

| Output | Type | Description |
|---|---|---|
| `image` | IMAGE | The image, the same as Load Image gives (EXIF rotation applied). |
| `mask` | MASK | From the image's transparency, 1 where it is transparent. A small 64x64 mask of zeros for images without transparency. |
| `name` | STRING | The file name without extension. |
| `index` | INT | The image's place in the folder, sorted by name (`0` is the first). |
| `total` | INT | How many images are in the folder. |

The node shows the file it loaded. A file that can't be read is skipped and another random one is loaded instead; the node lists what it skipped. With `no_repeats`, an unreadable file is not tried again until the next round.

Supported files: the same as the Batch Image Loader, directly in the folder (not in subfolders).

### PromptGen Paired Filenames

Makes two file names that share one number on every run, for example `prompt_0001.txt` and `image_0001.png`. Made for batch work where each text file belongs to an image (or any other pair of files).

| Input | Type | Description |
|---|---|---|
| `current_number` | INT | The number used on the next run. Type a number to jump to it. |
| `auto_increment` | BOOLEAN | On (the default): the number goes up by 1 on every run. Off: the same number every run. |
| `digits` | INT | How many digits the number is padded to: `4` gives `0001`. Default 4. |
| `folder_a` / `folder_b` | STRING | Folder of each file: a full path such as `D:\batch\prompts`, or a folder inside ComfyUI's `output` folder such as `promptgen/prompts`. Empty means the `output` folder itself. |
| `prefix_a` / `prefix_b` | STRING | The name before the number, for example `prompt` and `image`. Empty gives just the number. |
| `extension_a` / `extension_b` | STRING | For example `.txt` and `.png`. The dot is optional. |
| `queue_from` / `queue_to` | INT | The range the **Queue range** button queues, both included. |

| Output | Type | Description |
|---|---|---|
| `number` | INT | The number for this run. |
| `folder_a` / `folder_b` | STRING | The full folder path. |
| `filename_a` / `filename_b` | STRING | The file name with extension, for example `image_0001.png`. |
| `path_a` / `path_b` | STRING | Folder and file name together. |

**Queue range button:** queues one run for every number from `queue_from` to `queue_to`, for example 1 to 50 queues 50 runs with numbers 1, 2, ... 50. Each run gets exactly its own number. Afterwards `current_number` shows `queue_to + 1`.

The node shows the two names of its last run. It only makes names: it doesn't check that the files exist or create them.

### PromptGen Load Text File

Loads one text file by folder and file name. Connect `folder_a` and `filename_a` of **Paired Filenames** to it (drag the output onto the field).

| Input | Type | Description |
|---|---|---|
| `folder` | STRING | A full path, or a folder inside ComfyUI's `output` folder. Ignored when `filename` is a full path. |
| `filename` | STRING | For example `prompt_0001.txt`. The `.txt` may be left out. A full path also works. |
| `if_missing` | list | **error** (the default): the run stops with the path it looked for. **empty text**: outputs an empty text instead. |

| Output | Type | Description |
|---|---|---|
| `text` | STRING | The contents of the file. |
| `name` | STRING | The file name without extension. |
| `path` | STRING | The full path of the file. |

### PromptGen Load Image File

Loads one image by folder and file name. Connect `folder_b` and `filename_b` of **Paired Filenames** to it.

| Input | Type | Description |
|---|---|---|
| `folder` | STRING | A full path, or a folder inside ComfyUI's `output` folder. Ignored when `filename` is a full path. |
| `filename` | STRING | For example `image_0001.png`. The extension may be left out if it is one of the supported image types. A full path also works. |

| Output | Type | Description |
|---|---|---|
| `image` | IMAGE | The image, the same as Load Image gives (EXIF rotation applied). |
| `mask` | MASK | From the image's transparency, 1 where it is transparent. |
| `name` | STRING | The file name without extension. |
| `path` | STRING | The full path of the file. |

Both loaders load the file again when it changes on disk, even if the name stays the same. A missing image always stops the run, with the path it looked for.

### PromptGen Save Settings

Saves the settings of a run as a `.json` file and shows them on the node. Connect the positive and negative prompt yourself. The sampler settings, models, LoRAs and resolution are read from the running workflow, so you don't need to wire those in.

What it records:
- **Prompts:** what you type in, or connect to, `positive_prompt` and `negative_prompt`. `null` when the box is empty.
- **Samplers:** for every **KSampler** and **KSampler Advanced**, `seed` / `noise_seed`, `steps`, `cfg`, `sampler_name`, `scheduler` and `denoise`. The advanced sampler also records `add_noise`, `start_at_step`, `end_at_step` and `return_with_leftover_noise`. The seed is the one actually used in that run, even when the KSampler's seed is set to *randomize*. Values connected from primitive nodes or from **PromptGen Random Float** are recorded as the number that was used.
- **Model:** `model` is the name of the first model loader (Load Checkpoint, Load Diffusion Model / UNET, GGUF loaders and other nodes with a `ckpt_name`, `unet_name` or `model_name` input). `models` lists every loader with its node id and type.
- **LoRAs:** `loras` lists every LoRA in the workflow with its name and strengths: `strength_model` and `strength_clip` for Load LoRA, `strength_model` for LoraLoaderModelOnly, and `strength` for multi-LoRA nodes such as rgthree's Power Lora Loader (only LoRAs that are switched on). It's an empty list when there are none.
- **Resolution:** taken from the connected image if there is one, otherwise from the Empty Latent Image node.

| Input | Type | Description |
|---|---|---|
| `filename_prefix` | STRING | Works the same as in Show / Save Text. Default `promptgen/settings`. |
| `image` (optional) | IMAGE | Connect the decoded image, for example from VAE Decode. The node then runs after the image is made and records its real size. |
| `filename` (optional) | STRING | Works the same as in Show / Save Text, for example the `name` from the Counter or the Batch Text Loader. The file gets `.json` instead of `.txt`. |
| `positive_prompt` (optional) | STRING | The positive prompt. Type it in the box, or connect any text output to it, for example the Batch Text Loader's `text`. |
| `negative_prompt` (optional) | STRING | The negative prompt. Type it in the box or connect a text output. |

| Output | Type | Description |
|---|---|---|
| `json` | STRING | The saved JSON text. |

Example file:
```json
{
  "positive_prompt": "A 2d european comicbook illustration of a cow standing on a water lily ...",
  "negative_prompt": "blurry, low quality",
  "model": "sdxl.safetensors",
  "models": [ { "node": "4", "type": "CheckpointLoaderSimple", "name": "sdxl.safetensors" } ],
  "loras": [
    { "node": "10", "type": "LoraLoader", "name": "comic_style.safetensors",
      "strength_model": 0.8, "strength_clip": 0.6 }
  ],
  "resolution": { "width": 832, "height": 1216, "batch_size": 1, "source": "image" },
  "samplers": [
    { "node": "3", "type": "KSampler", "seed": 123456, "steps": 30, "cfg": 6.5,
      "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0 }
  ]
}
```


### PromptGen Load Settings

Loads a settings `.json` written by [Save Settings](#promptgen-save-settings) and gives you its values as outputs you can plug straight into CLIP Text Encode, KSampler and Empty Latent Image. Load one file, or click **Queue all settings files** to run once for every file in the folder, for example to remake a whole batch with another model or upscale it.

| Input | Type | Description |
|---|---|---|
| `folder` | STRING | A full path such as `D:\renders\settings`, or a folder inside ComfyUI's `output` folder such as `promptgen/settings`. Default `promptgen`. Only `.json` files are used, so prompts and images in the same folder don't get in the way. |
| `index` | INT | Which file to load. `0` is the first file. Files are sorted by name. |
| `auto_increment` | BOOLEAN | On (the default): `index` goes up by 1 on every run, so each run loads the next file. Off: the same file every run. |
| `when_done` | list | What happens after the last file. **stop**: the run stops with a message saying all files are done. **start over**: it goes back to the first file. |
| `filename` (optional) | STRING | Load this one file instead of the one at `index`, for example `prompt_0003` or `prompt_0003.json`, or a full path. Empty (the default) uses `index`. You can also connect the `filename_a` of [Paired Filenames](#promptgen-paired-filenames) here. |
| `sampler_index` (optional) | INT | If the saved run had more than one KSampler (for example a base and a refiner pass), which one to output. `0` is the first. |

| Output | Type | Description |
|---|---|---|
| `positive_prompt` | STRING | The positive prompt. Empty text if none was saved. |
| `negative_prompt` | STRING | The negative prompt. Empty text if none was saved. |
| `seed` | INT | The seed that was used (`noise_seed` for KSampler Advanced). |
| `steps` | INT | Steps. |
| `cfg` | FLOAT | CFG. |
| `sampler_name` | list | The sampler. Connects to a KSampler's `sampler_name`. |
| `scheduler` | list | The scheduler. Connects to a KSampler's `scheduler`. |
| `denoise` | FLOAT | Denoise. |
| `width` / `height` | INT | The image size. Connect to Empty Latent Image. |
| `model` | STRING | The name of the first model loader, for example `sdxl.safetensors`. It's text, so it can't pick the model in Load Checkpoint for you; use it to check or to put in a file name. |
| `json` | STRING | The whole file as text, for [Get Setting](#promptgen-get-setting). |
| `name` | STRING | The file name without `.json`, for example `prompt_0001`. Useful as the `filename` for what you save. |
| `index` | INT | The index of the file that was loaded. |
| `total` | INT | How many `.json` files are in the folder. |

**Queue all settings files button:** counts the files left in the folder, from `index` to the end, and queues exactly that many runs.

**Missing settings:** a value that isn't in the file gets KSampler's default (seed 0, 20 steps, cfg 8, euler, normal, denoise 1) or 1024 for the size, and the node lists which ones it filled in under the file name. This also happens for a value Save Settings could only record as `"(from <node> node <id>)"`.

### PromptGen Get Setting

Reads any one value from a settings file, for the things Load Settings has no output for. Connect Load Settings' `json` to it.

| Input | Type | Description |
|---|---|---|
| `json` | STRING | The settings JSON, from Load Settings' `json`. |
| `key` | STRING | Where the value is, with dots between the parts. Numbers pick an entry of a list: `0` is the first, `-1` the last. Examples: `samplers.0.cfg`, `samplers.1.denoise`, `resolution.batch_size`, `loras.0.name`, `loras.0.strength_model`, `models.0.name`. |
| `default` | STRING | Used when the key isn't in the file. Default empty. |

| Output | Type | Description |
|---|---|---|
| `text` | STRING | The value as text. Lists and objects come out as JSON. |
| `int` | INT | The value as a whole number (rounded). `0` if it isn't a number. |
| `float` | FLOAT | The value as a number. `0.0` if it isn't a number. |
| `found` | BOOLEAN | True if the key is in the file. |

The node shows the value it read after each run.

### PromptGen Batch Video Loader

Works like the Batch Image Loader, but for videos. Each run loads the next video from a folder: all its frames, its frame rate and its audio. Made for the VR180 workflow, but it works for anything that takes frames. It is in the **PromptGen/video** category, like the other video nodes.

| Input | Type | Description |
|---|---|---|
| `folder` | STRING | A full path such as `D:\videos\mono`, or a folder inside ComfyUI's `output` folder. Empty means the `output` folder itself. |
| `index` | INT | Which video to load. `0` is the first. Videos are sorted by name. |
| `auto_increment` | BOOLEAN | On (the default): `index` goes up by 1 on every run. Off: the same video every run. |
| `when_done` | list | **stop** or **start over** after the last video, as in the other batch loaders. |
| `start_frame` | INT | Skip this many frames at the start. Default 0. |
| `max_frames` | INT | Load at most this many frames. `0` (the default) loads the whole video. |

| Output | Type | Description |
|---|---|---|
| `frames` | IMAGE | All loaded frames as one image batch. |
| `fps` | FLOAT | The video's frame rate, for example `29.97`. Connect it to the save node so the result plays at the same speed. |
| `audio` | AUDIO | The audio for the loaded frames (cut to match `start_frame` / `max_frames`). Empty when the video has no sound. |
| `name` | STRING | The file name without extension, for example `holiday_01`. Connect it to the save node's `name` / `filename`. |
| `index` | INT | The index of the video that was loaded. |
| `total` | INT | How many videos are in the folder. |

**Queue all videos button:** counts the videos left in the folder and queues exactly that many runs.

Supported files: `.mp4`, `.mov`, `.mkv`, `.webm`, `.avi` and `.m4v`, directly in the folder.

**Memory:** ComfyUI keeps frames as float images, so every frame of a 1280 pixel tall 16:9 video takes about 35 MB of RAM (plus about 12 MB for its depth map). A 20 second clip at 30 fps is about 600 frames, or roughly 28 GB. For longer videos, set `max_frames` (and `start_frame`) to do the video in parts.

### PromptGen Video List Loader

Type your videos, one per line, in the order they should play, and click **▶ Render & join all videos**. That's all: each video goes through the workflow (depth, stereo, save) in its own run, so only one video is in memory at a time, and [Join Videos](#promptgen-join-videos) combines the clips into one video after the last run. The videos can be in different folders.

```
D:\clips\intro.mp4
"D:\holiday\day 2\beach.mov"
D:\holiday\day 3\boat.mp4 | in 0:05.000 | out 0:20.000
# D:\clips\not_this_one.mp4
```

**Trimming (in/out points):** under the list, pick a clip and click **✂ Trim…** (also in the node's right-click menu). A large trim editor opens with a big player and a timeline you can click and drag. Step with the buttons or the keys: `←` / `→` one frame, `Ctrl+←` / `Ctrl+→` 10 frames, `Shift+←` / `Shift+→` one second, `Space` play/pause, mouse wheel on the timeline one frame. The current frame number and time are shown in fields you can type into to jump there. Press `I` or **Set in here** and `O` or **Set out here** to set the in and out points, or type the exact frame number or time into the In and Out fields. `Shift+I` / `Shift+O` jump to them, `L` plays just the part that will be used, `Page Up` / `Page Down` go to the other clips and `Esc` closes the editor. The editor writes the times into that clip's line, for example `D:\clips\intro.mp4 | in 0:03.200 | out 0:41.000`, so they are saved with the workflow and you can also type or change them by hand (seconds like `41` or `m:ss.mmm`). The frame at `out` is not included; the editor shows the last frame that is. **Clear in and out** goes back to the whole clip. The browser plays H.264 MP4, MOV and WebM files; many browsers can't play H.265, MKV or AVI, but the loader still reads them, so type the frames or times for those. The player only reads files: it streams the listed video from ComfyUI's server, and only video files.

Each line is a full path (quotes from Windows' *Copy as path* are fine) or a path inside ComfyUI's `output` folder. Lines starting with `#` are skipped. Every file in the list is checked on every run, so a typo stops the first run instead of the last.

The outputs are `frames`, `fps`, `audio`, `name`, `index` (the line, from 0) and `total` (the number of videos in the list). Connect `index` and `total` to Join Videos. When two videos in the list have the same file name (for example `Shot010\001.mp4` and `Shot020\001.mp4`), `name` gets the folder in front (`Shot010_001`, `Shot020_001`), so the saved clips don't end up as `001` and `001_2`.

**▶ Render & join all videos button:** queues one run per video, all with the settings the workflow has at the moment you click. Each click is its own batch, so you can queue several back to back without waiting, for example the same shots at strength 0.1, then change it to 0.3 and click again. Each batch is joined into its own video (with the same prefix you get `joined_00001`, `joined_00002`, ...). ComfyUI's own Run button also works: each Run loads the next video of the list.

### PromptGen Join Videos

Put it after Save VR180 Video. On every run it remembers the clip that was just saved. On the run of the last clip (`index` = `total` - 1) it joins all of them, in list order, into one video such as `output/vr180/joined_00001_180_LR.mp4`, and shows it on the node.

Joining is fast and loses no quality: the picture of each clip is copied as it is, not encoded again. Only the sound is re-encoded into one track (AAC, or the clip's lossless codec if you saved with ALAC/FLAC/PCM). A clip without sound gets silence, so picture and sound stay in step. The clips may have different frame rates, but they must have the same resolution, codec and pixel format, which they do when they come from the same Save VR180 Video node.

The list of clips is kept in a small file in `output/.promptgen_join/` (one per Join Videos node), so it survives a ComfyUI restart half way, and you can change `filename_prefix` between runs without losing clips. Each click of **▶ Render & join all videos** is its own batch and gets its own joined video. If a clip went wrong, fix it and click the button again.

| Input | Type | Description |
|---|---|---|
| `clip_path` | STRING | Connect Save VR180 Video's `path`. |
| `index`, `total` | INT | Connect the Video List Loader's `index` and `total`. |
| `filename_prefix` | STRING | Folder and/or prefix of the joined video. Default `vr180/joined`. The prefix used on the last clip's run names the joined video. |
| `add_180_LR_suffix` | BOOLEAN | Add `_180_LR` to the file name. Default on. |
| `write_vr180_metadata` | BOOLEAN | Write the VR180 metadata into the joined MP4/MOV. Default on. |
| `audio_bitrate_kbps` | INT | For AAC / Opus sound. Default 320. |
| `delete_clips_after_join` | BOOLEAN | Delete the single clips once the joined video is written. Default off, so a clip can still be redone. |
| `join_these_files` | STRING | Optional. Clips you already have, one path per line, in order (full paths or paths inside the output folder). When it has paths, queueing joins them right away and `clip_path`, `index` and `total` are ignored, so a Join Videos node on its own is enough. |

| Output | Type | Description |
|---|---|---|
| `path` | STRING | Full path of the joined video. Empty on the runs before the last clip. |
| `status` | STRING | What happened, for example `Waiting for clip(s) 2, 3` or `Joined 4 clips (83.2 s) into vr180/joined_00001_180_LR.mp4`. |

It also works after other save nodes that output a path, and with the Batch Video Loader instead of the list (its `index` and `total` work the same way).

### PromptGen Depth to VR180 Stereo

Turns a mono video or photo plus a depth map into 180° side-by-side stereo, left eye on the left (VR180 LR). Connect its `stereo` output to **Save VR180 Video**, or for a photo to **Save VR180 Image**. Hover over any setting in ComfyUI to see what it does.

How it works: the source is treated as a normal (pinhole) camera with the field of view you set, and is placed on a 180° x 180° dome for each eye, like a window you look through, so things keep their real size in the headset. Everything outside the frame is black, and the frame keeps straight edges. For every pixel of each eye, the node walks along that eye's line of sight, from near to far, and stops at the first point where the depth map says there's a surface (the shift for a point is about IPD/2 divided by its distance). It then reads the colour from the source at that spot. Because every output pixel reads from the source, there are never holes to fill. At the edges of near objects the background stretches a little instead. Nothing is generated or inpainted.

The node only prepares the clip and renders one preview frame. The Save node renders the frames a few at a time on the GPU and streams them straight into the video file, because a full 7680x3840 frame takes 350 MB as an image and a whole clip would not fit in memory.

The node only shows the settings you're likely to change. Everything else is on the optional [VR180 Advanced Settings](#promptgen-vr180-advanced-settings) node.

| Input | Type | Description |
|---|---|---|
| `depth_format` | list | What kind of depth you connect. See the table below. Default `DA3 Metric-Large raw`. |
| `resolution` | list | Side-by-side output size, from `2880x1440` up to `8192x4096`. Each eye is square. **match source sharpness** picks the size that keeps the source's pixels per degree (capped at 4096 per eye). **custom** uses `custom_eye_size` from the advanced settings. Default `5760x2880`. |
| `hfov_deg` | FLOAT | How wide the original camera saw (horizontal field of view). Sets how big things look in the headset. Default 65°, about a 28 mm lens on full frame. Phones' main cameras are about 65-75°. |
| `strength` | FLOAT | How strong the 3D effect is. 1 is real life, 0 is flat, 2 is twice as strong. Default 1. |
| `window_distance_m` | FLOAT | How far away the picture's frame appears. 0 (the default) is infinitely far, so the frame sits behind everything. Try 2 if things cut off by the edge feel odd. |
| `debug_view` | list | What the `debug` output shows, see [Finding artifacts](#finding-artifacts). |
| `preview_frame` | INT | Which frame the `preview` and `debug` outputs show. |
| `keep_original_eye` | list | **none** (the default): both eyes are made from the depth, each moved by half the IPD. **left** / **right**: that eye is the original picture, pixel for pixel, and only the other eye is made from the depth (moved by the full IPD, so the 3D is just as strong). See [Keeping the original as one eye](#keeping-the-original-as-one-eye). |
| `images` (optional) | IMAGE | The source frames, for example from the Batch Video Loader. If not connected, the frames stored in `da3_geometry` are used. |
| `da3_geometry` (optional) | DA3_GEOMETRY | From ComfyUI's **Run Depth Anything 3** node. The best option: the node uses the raw depth and also the sky mask (sky is set to infinitely far). |
| `depth` (optional) | IMAGE | A depth image instead, for example from **Render Depth Anything 3**, Depth Anything V2 or Video Depth Anything. Its size may differ from the frames. |
| `advanced` (optional) | VR180_SETTINGS | A VR180 Advanced Settings node. Without it, its defaults are used. |

| Output | Type | Description |
|---|---|---|
| `stereo` | VR180_STEREO | The clip to render. Connect to Save VR180 Video. |
| `preview` | IMAGE | One rendered side-by-side frame at full output size. Connect a Preview Image node to check the settings before rendering a whole clip. |
| `info` | STRING | Output size, the source's angular size, its sharpness in pixels per degree, the nearest and median depth, and the largest shift. Also shown on the node. |
| `debug` | IMAGE | One eye-sized picture of `preview_frame`, chosen with `debug_view`. |

| `depth_format` | Use it for | How it is turned into metres |
|---|---|---|
| `metric depth (meters)` | Depth already in metres: Video Depth Anything metric models, Depth Anything V2 metric, or Render Depth Anything 3 with `raw` from a model whose raw output is metres | used as is |
| `DA3 Metric-Large raw` | `da3_geometry` (or Render Depth Anything 3 `raw`) from **Depth Anything 3 Metric-Large** | metres = raw x focal / 300, with the focal length in pixels at `da3_resolution` (the formula from the Depth Anything 3 authors) |
| `relative depth (far = bigger)` | `da3_geometry` from DA3 Small, Base or Mono-Large | scaled so the clip's median depth is `reference_depth_m` |
| `depth map, near = white` | Render Depth Anything 3 with `v2_style` or `min_max` | white = `near_m`, black = `far_m`, linear in between |
| `disparity map, near = white` | Depth Anything V2 (relative), Video Depth Anything (relative), MiDaS-style maps | white = `near_m`, black = `far_m`, linear in 1/distance |

### PromptGen VR180 Advanced Settings

The settings of Depth to VR180 Stereo you'll rarely change. Add it only when you need one of them, and connect its `advanced` output to the stereo node's `advanced` input. The defaults are what the stereo node uses without it.

| Setting | Default | What it does |
|---|---|---|
| `ipd_mm` | 64 | Distance between the eyes. `strength` multiplies it. |
| `depth_scale` | 1 | Multiplies every distance. Above 1 pushes the scene away (less 3D). Usually `strength` is all you need. |
| `focal_length_mm`, `sensor` | 0, full frame | If the focal length is above 0, it's used with the sensor size instead of `hfov_deg`. For phones, use the 35 mm equivalent focal length with the full frame sensor. |
| `fov_scale` | 1 | Fudge factor for how big the picture looks: 1.1 is 10% bigger. |
| `custom_eye_size` | 2880 | Per eye size when `resolution` is **custom**. |
| `min_depth_m` | 0.3 | Nothing is treated as nearer than this, which limits the biggest shift. |
| `near_outlier_percent` | 0.5 | Ignores the nearest this-many percent of the clip's depth when limiting the shift, so a few bad depth pixels can't cause big jumps. One limit for the whole clip. 0 is off. |
| `near_m`, `far_m` | 0.5, 30 | Only for the grey `near = white` depth images, which have no units: the distances white and black stand for. Metric depth brings its own near and far. |
| `reference_depth_m` | 3 | Only for `relative depth`: the clip's typical (median) distance. |
| `da3_resolution` | 504 | Only for `DA3 Metric-Large raw`: must be the same as `resolution` on Run Depth Anything 3, or the distances come out wrong. |
| `depth_blur_px` | 2 | Softens the depth map, in source pixels. |
| `depth_dilate_px` | 0 | Grows near objects in the depth map. Try 2-4 if hair or outlines leave a halo on the background. |
| `temporal_smoothing` | 0 | Averages the depth over frames to reduce flicker (0.3-0.6 is noticeable). |
| `straight_edges` | on | Keeps the picture's edges straight. Off: they dent and bulge with the depth. |
| `edge_feather_px` | 1 | Softens the picture's edge. |
| `method` | ray march | **ray march** takes the nearest surface along each eye's line of sight and keeps edges clean. **fixed point** is the older, faster method that can leave echoes next to outlines. |
| `iterations` | 3 | Only for **fixed point**: depth lookups per pixel. |
| `chunk_size` | 2 | Frames rendered at once on the GPU when saving. Each 2880 px eye pair needs roughly 1 GB of VRAM. Lower it if you run out. |

**Old workflows:** the first version of the stereo node, with every setting on the node, is still there as *Depth to VR180 Stereo (old, all settings)*, so workflows saved with it load and work the same. It's hidden from the node search. For new workflows, use the new node.

### PromptGen Save VR180 Video

Renders the stereo clip and saves it as a side-by-side video with the audio. The frames are rendered on the GPU a few at a time and streamed into the encoder, so memory use stays low even at 8K. A progress bar shows on the node and **Cancel** stops it (the unfinished file is deleted).

The file is named `<prefix><name>_180_LR.mp4`, for example `output/vr180/holiday_01_180_LR.mp4`. DeoVR, Skybox and HereSphere detect 180° side-by-side from the `_180_LR` in the name. The node also writes the VR180 metadata (Spherical Video V2 `st3d`/`sv3d`) into MP4 and MOV files, which YouTube and ffmpeg-based players read. Existing files are never overwritten: a second `holiday_01` becomes `holiday_01_2_180_LR.mp4`.

| Input | Type | Description |
|---|---|---|
| `stereo` | VR180_STEREO | From Depth to VR180 Stereo. |
| `fps` | FLOAT | Frame rate. Connect the Batch Video Loader's `fps`. |
| `filename_prefix` | STRING | Folder and/or prefix inside the `output` folder, combined with `name` like the text save nodes do. Default `vr180/`. Without a `name` the files are numbered: `vr180/vr180_00001_180_LR.mp4`. |
| `add_180_LR_suffix` | BOOLEAN | Add `_180_LR` to the file name. Default on. |
| `write_vr180_metadata` | BOOLEAN | Write the VR180 metadata (MP4/MOV). For MKV the stereo mode is written instead. Default on. |
| `container`, `codec`, `crf`, `preset`, `pixel_format`, `audio_codec`, `audio_bitrate_kbps` | | The encoder settings, the same as in [Save Video (High Quality)](#promptgen-save-video-high-quality). Defaults: MP4, H.265 (libx265), CRF 14, preset slow, yuv420p, AAC 320 kbps. H.265 at a given CRF is about as good as H.264 at a CRF 4-6 higher, so CRF 14 here matches the High Quality node's H.264 CRF 16-18. Don't judge quality by file size: most of a VR180 frame is black around the picture, which costs almost nothing, and at 2880 per eye a 65° picture is only about 1040 pixels wide. For more detail use a bigger `resolution`, not a lower CRF. |
| `audio` (optional) | AUDIO | Connect the Batch Video Loader's `audio`. |
| `name` (optional) | STRING | Connect the Batch Video Loader's `name`. |

| Output | Type | Description |
|---|---|---|
| `path` | STRING | Full path of the saved video. |

**Which codec:** use H.265. Headsets decode it in hardware up to 8192 px wide, and H.264 files that big often stutter or don't play. `h265 (libx265)` runs on the CPU and is slow at these sizes (often 1-3 frames per second). On an NVIDIA card, `h265 NVIDIA (hevc_nvenc)` is many times faster at a slightly bigger file. `h264 NVIDIA` can't go above 4096 px wide, so it only works with the 2880x1440 and 3840x1920 presets.

### PromptGen Save Video (High Quality)

A replacement for ComfyUI's Save Video with all the quality settings. It takes the `VIDEO` from ComfyUI's **Create Video** (or Load Video) node. Frames are encoded 8 at a time, so it doesn't need extra memory, and it uses the PyAV / FFmpeg that comes with ComfyUI, so there's nothing else to install.

| Input | Type | Description |
|---|---|---|
| `video` | VIDEO | From Create Video. Leave Create Video's `codec` on **none**, so the frames reach this node without being compressed first. |
| `filename_prefix` | STRING | Folder and/or prefix inside the `output` folder. Default `video/ComfyUI`, which gives `output/video/ComfyUI_00001.mp4`. |
| `container` | list | `mp4` (plays everywhere), `mkv` or `mov`. |
| `codec` | list | `h264 (libx264)` (default), `h265 (libx265)`, or the NVIDIA encoders `h264_nvenc` / `hevc_nvenc` (much faster, need an NVIDIA card). |
| `crf` | INT | Quality: lower is better and bigger. **0 is lossless.** 12-18 looks the same as the original, 23 is what most tools use. Default 16. For NVIDIA this is the `cq` value (0 = lossless mode). |
| `preset` | list | Slower makes a smaller file at the same quality. Default `slow`. |
| `pixel_format` | list | `yuv420p` (default) plays everywhere. `yuv420p10le` is 10-bit: less banding in skies and gradients, plays on most modern players. `yuv444p` / `yuv444p10le` keep full colour detail, but many players (and browsers) can't play them. |
| `audio_codec` | list | `aac` (default, plays everywhere), `alac (lossless)`, `flac (lossless)`, `pcm 16-bit` / `pcm 24-bit (uncompressed)` (mkv or mov only) or `opus`. |
| `audio_bitrate_kbps` | INT | For AAC and Opus, 64-512. Default 320, which is very high quality. |
| `filename` (optional) | STRING | A name for the file, for example the Batch Video Loader's `name`. Combined with the prefix like the text save nodes do. Without it the files are numbered. |

The saved video is shown on the node. Colours are converted with the BT.709 matrix and tagged as such, so they look the same in every player (ComfyUI's own frames are sRGB).

Good settings:
- **Highest quality that still plays everywhere:** mp4, h264, CRF 12-16, preset slow, yuv420p, AAC 320.
- **Archive / lossless:** mkv, h264 or h265, CRF 0, yuv444p, flac.

### PromptGen Save VR180 Image

The photo version of Save VR180 Video. Renders the stereo picture from **Depth to VR180 Stereo** and saves it as a side-by-side image, left eye on the left. Feed the stereo node a single image (from Load Image or the Batch Image Loader) and its depth. If the clip has several frames, each one is saved as its own image.

The file is named `<prefix><name>_180_LR.png`, for example `output/vr180/beach_180_LR.png`. DeoVR, Skybox and HereSphere show files with `_180_LR` in the name as 180° 3D photos. Existing files are never overwritten.

| Input | Type | Description |
|---|---|---|
| `stereo` | VR180_STEREO | From Depth to VR180 Stereo. |
| `filename_prefix` | STRING | Folder and/or prefix inside the `output` folder. Default `vr180/`. Without a `name` the files are numbered: `vr180/vr180_00001_180_LR.png`. |
| `format` | list | `png` (lossless, big) or `jpg` (much smaller). Default png. |
| `jpg_quality` | INT | Only for jpg. Default 95, which looks the same as png. Saved without colour subsampling. |
| `add_180_LR_suffix` | BOOLEAN | Add `_180_LR` to the file name. Default on. |
| `name` (optional) | STRING | For example the Batch Image Loader's `name`. |

| Output | Type | Description |
|---|---|---|
| `path` | STRING | Full path of the (last) saved image. |

The saved image is shown on the node.

### PromptGen VR180 to Flat

The opposite of Depth to VR180 Stereo: takes a VR180 picture (both eyes, side by side or over-under) and makes a normal, flat picture of one eye, as if a normal camera had stood where that lens was. It also works out the depth by comparing the two eyes, the way your own eyes do. Works on a single photo (from Load Image) or on a batch of frames. For whole video files use [Batch VR180 Video to Flat](#promptgen-batch-vr180-video-to-flat) instead, which needs far less memory.

How it works: for every pixel of the flat picture, the node takes its direction (from `hfov_deg`, `yaw_deg` and `pitch_deg`) and reads the eye image in that direction. Both eyes are projected onto the same flat image plane, so they become a *rectified* stereo pair: a point shows up on the same row in both, shifted sideways by `focal length x IPD / distance`. The node finds that shift for every pixel with semi-global matching (census cost, 4 directions, sub-pixel), checks it from both eyes, fills the parts only one eye can see from the background, and turns it into distance in metres. It runs on the GPU and needs nothing extra installed.

| Input | Type | Description |
|---|---|---|
| `images` | IMAGE | One VR180 picture, or a batch of frames. |
| `eye` | list | `left` (default) or `right`: which eye becomes the flat picture. The depth is from this eye's point of view too. |
| `layout` | list | How the eyes are arranged: `side by side (left \| right)` (default, files named `_180_LR` or `_LR`), `side by side (right \| left)`, or `over-under` with left or right on top (`_TB`, `_OU`). |
| `projection` | list | `half equirectangular (VR180)` (default): what almost every VR180 file uses, each eye a square with stretched edges. `fisheye (equidistant)`: each eye a round circle, as raw dual-fisheye cameras record. |
| `hfov_deg` | FLOAT | How wide the flat picture sees, in degrees. Default 90. 65 looks like a phone camera; beyond about 120 the sides look stretched (that's what flat pictures do). |
| `yaw_deg`, `pitch_deg` | FLOAT | Turn the view right (+) / left (-) and up (+) / down (-). Default 0, straight ahead. |
| `width`, `height` | INT | Output size. Default 1920 x 1080. |
| `estimate_depth` | BOOLEAN | Work out the depth. Default on. Off is faster; the depth outputs are then black. |
| `ipd_mm` | FLOAT | Distance between the camera's two lenses. Default 64; most VR180 cameras are 60-65 mm. If it's wrong, all distances are off by the same factor. |
| `depth_resolution` | INT | Width the eyes are compared at. Default 960. Higher gives finer depth, but is slower and needs much more memory. |
| `min_depth_m` | FLOAT | The nearest distance looked for. Default 0.5 m. Lower finds nearer things, but is slower and makes more mistakes. |
| `smoothness` | FLOAT | How strongly the depth is kept smooth. Default 1. Higher = fewer specks, less detail. |
| `temporal_smoothing` | FLOAT | Averages the depth over frames to reduce flicker. Default 0 (off). |
| `preview_near_m`, `preview_far_m` | FLOAT | For `depth_preview`: the distances shown as white and black. Default 0.5 and 30 m. |
| `fisheye_fov_deg` | FLOAT | Only for fisheye: the angle the circle covers edge to edge. Default 180. |
| `chunk_size` | INT | Frames worked on at once on the GPU. Default 4. Lower it if you run out of memory. |

| Output | Type | Description |
|---|---|---|
| `image` | IMAGE | The flat picture of the chosen eye. |
| `other_eye` | IMAGE | The other eye with exactly the same view. Together with `image` it's a rectified stereo pair, for example for another depth or 3D tool. |
| `depth` | IMAGE | Depth in **metres** (not 0..1), from the chosen eye, along the view direction. Infinitely far (sky) is written as 1000. Connect it to Depth to VR180 Stereo's `depth` with `depth_format` **metric depth (meters)** to make a new VR180 version with different settings. |
| `depth_preview` | IMAGE | The depth as a grey picture you can look at and save: near = white, black = `preview_far_m` and farther, linear in 1/distance. That's the same as `disparity map, near = white` on Depth to VR180 Stereo, with the same near and far. |
| `info` | STRING | Sizes, the matching size and range, how much of the picture passed the left/right check, and the nearest and median depth. Also shown on the node. |

### PromptGen Batch VR180 Video to Flat

Loads one VR180 video from a folder, like the [Batch Video Loader](#promptgen-batch-video-loader), and turns it into a flat video of one eye plus depth, a few frames at a time as they are decoded. The big stereo frames are never all in memory at once (a 5760x2880 frame would take 200 MB as a ComfyUI image); only the flat results are kept. Each run loads the next video, and **Queue all videos** queues one run for every video left in the folder.

Inputs: `folder`, `index`, `auto_increment`, `when_done`, `start_frame` and `max_frames` work as in the Batch Video Loader. `keep_other_eye` (default off) fills the `other_eye` output; off saves memory and `other_eye` is a small black picture. All the other inputs are the same as on [VR180 to Flat](#promptgen-vr180-to-flat).

| Output | Type | Description |
|---|---|---|
| `image`, `other_eye`, `depth`, `depth_preview` | IMAGE | As on VR180 to Flat, one per frame. |
| `fps` | FLOAT | The video's frame rate. Connect it to Create Video. |
| `audio` | AUDIO | The audio for the converted frames. Empty when the video has no sound. |
| `name` | STRING | The file name without extension. Connect it to the save node's `filename`. |
| `index`, `total` | INT | The index of the loaded video and how many there are. |

**Memory:** ComfyUI keeps frames as float images, so every flat 1920x1080 frame takes about 25 MB for `image` plus about 8 MB for each depth output, about 41 MB in all (25 MB more with `keep_other_eye` on). A minute at 30 fps is about 74 GB of RAM. For long videos, use `max_frames` and `start_frame` to do the video in parts, or lower `width` and `height`.

---

### PromptGen Crop for Video

Crops part of a big picture for a video model (for example MiniMax H3) and remembers where the crop came from, so [Composite Video Frames](#promptgen-composite-video-frames) can paste the generated frames back. Paint a mask on the picture (Load Image > Open in MaskEditor) or set `x`, `y`, `width` and `height`; a painted mask wins. The crop keeps the picture's own pixels; the video model can make its frames at any size, they are scaled back to the crop.

| Input | Description |
|---|---|
| `image` | The whole picture. |
| `x`, `y`, `width`, `height` | The crop in the picture's pixels. `width`/`height` 0 = to the edge. |
| `mask` | Optional: crop to the box around the painted mask. |

| Output | Type | Description |
|---|---|---|
| `crop` | IMAGE | The crop. Use it as the video's first frame. |
| `crop_info` | PROMPTGEN_CROP | Where the crop was, and the original picture. Connect to Composite Video Frames. |
| `width`, `height` | INT | The crop's size in pixels. |
| `info` | STRING | The crop box. |

### PromptGen Composite Video Frames

Pastes the frames of a video made from a Crop for Video crop back into the whole picture. Put it between **VAE Decode** and **Create Video**: VAE Decode's frames are still uncompressed there, so the video is compressed only once, by Create Video and Save Video as usual. The sound from VAE Decode Audio goes straight to Create Video; the frame count doesn't change, so it stays in sync.

The frames are scaled back to the crop's size (any model size works; a crop with about the same shape as the video looks best), faded in over `feather` pixels (sides on the picture's own edge are not faded), and their colour is matched to the picture in a band along the edge. The rest of every frame is the untouched picture.

| Input | Description |
|---|---|
| `frames` | The generated frames, from VAE Decode. |
| `crop_info` | From Crop for Video. |
| `feather` | Width of the soft edge in pixels (default 48). |
| `color_match` | `per frame (smoothed)` follows brightness and colour drift over time, `first frame only` applies one fixed correction, `off`. |

| Output | Type | Description |
|---|---|---|
| `frames` | IMAGE | The whole picture with the video pasted in, one per frame. Connect to Create Video. |
| `info` | STRING | What was done. |

The output frames are exactly the size of the uncropped picture. They are full-size float images, so memory grows with picture size and frame count (a 1440x1440 picture takes about 25 MB per frame).

### PromptGen Trapezium Warp (fake perspective)

Fakes a change of perspective by squeezing or stretching the picture into a trapezium: you set how wide the top and the bottom should be, in % of the picture, and every row in between is scaled around the centre. The output is the same size as the input. Top 120 / bottom 100 looks like looking down on the scene, top 80 / bottom 100 like looking up. Where a row is wider than 100% its sides are cropped; where it is narrower, the gap on each side is filled by repeating that row's outermost pixel, so there are no black corners. Works on a single picture or a batch of frames. Found under PromptGen/image.

| Input | Type | Description |
|---|---|---|
| `image` | IMAGE | A picture (e.g. from Load Image) or a batch of frames. |
| `top_width_percent` | FLOAT | Width of the top row, in % of the picture. Default 100, 10 to 400. |
| `bottom_width_percent` | FLOAT | Width of the bottom row. Default 100, 10 to 400. |
| `true_perspective` | BOOLEAN | Off (default): every row keeps its height and the width changes evenly from top to bottom. On: behaves like a really tilted plane, so the rows bunch up towards the narrow edge (the far side looks farther away). Usually more convincing for big differences. |
| `interpolation` | list | `bilinear` (default, smooth), `bicubic` (a bit sharper) or `nearest` (hard pixels, for pixel art or masks). |

| Output | Type | Description |
|---|---|---|
| `image` | IMAGE | The warped picture, the same size as the input. |

### PromptGen Color Key (remove background colour)

Makes a cut-out from a picture on a plain background, white by default. Every pixel is "unmixed" from the key colour (like GIMP's Color to Alpha): a pixel that is half red and half white along an edge gets an alpha of about 0.5, so the edges come out antialiased instead of jagged. `tolerance` and `softness` then decide what is removed completely and what is solid. `shrink_px` pulls the edge in to get rid of fringes, and `despill` takes the white out of the half-transparent edge pixels so they don't glow over a dark background. Connect `image` and `alpha` to [Composite Image](#promptgen-composite-image).

| Input | Type | Description |
|---|---|---|
| `image` | IMAGE | A picture (or frames) on a plain background. |
| `key_color` | STRING | The background colour to remove: `#ffffff` (default), `#fff` or `255,255,255`. |
| `tolerance` | FLOAT | How different from the key colour a pixel may be and still be removed completely, 0..1. Default 0.04. Raise it for noisy or JPEG backgrounds. |
| `softness` | FLOAT | Above the tolerance the alpha rises from 0 to 1 over this range. Default 0.5. 1 = fully unmixed (smoothest edges, but light parts of the subject turn see-through); lower makes light parts solid; 0 = hard edges. |
| `shrink_px` | INT | Pulls the edge of the cut-out in by this many pixels. Default 1. Raise it if a light fringe shows. |
| `feather_px` | FLOAT | Blurs the alpha's edge a little after shrinking. Default 0.5; 0 = off. |
| `despill` | BOOLEAN | Removes the key colour from the half-transparent edge pixels. Default on. |

| Output | Type | Description |
|---|---|---|
| `image` | IMAGE | The picture, with the key colour taken out of its edges when `despill` is on. |
| `alpha` | MASK | 1 = keep (the subject), 0 = background. |
| `mask` | MASK | The same, inverted (1 = background), the way Load Image gives its MASK. |

### PromptGen Composite Image

Puts one picture (`foreground`) on top of another (`background`), using an optional `alpha` for the see-through parts. With both offsets at 0 the foreground is centred; `x_offset` moves it right (+) or left (-) and `y_offset` down (+) or up (-), in background pixels. `scale` resizes the foreground (and its alpha) first. The output is the size of the background; anything that sticks out is cut off. Batches work: a single background or foreground is used for every frame. It also outputs where the foreground ended up as a black and white mask, so you can save it separately.

| Input | Type | Description |
|---|---|---|
| `background` | IMAGE | The picture underneath. Sets the output size. |
| `foreground` | IMAGE | The picture on top, e.g. Color Key's `image`. |
| `x_offset`, `y_offset` | INT | Position in background pixels, 0, 0 = centred. |
| `scale` | FLOAT | Size of the foreground. Default 1 (its own pixel size). |
| `opacity` | FLOAT | 1 = solid (default), 0 = invisible. |
| `invert_alpha` | BOOLEAN | Turn on when the mask is 1 for the background (Load Image's MASK, Color Key's `mask`). Default off. |
| `alpha` | MASK | Optional. 1 = foreground, 0 = background shows through. Color Key's `alpha`. A different size is stretched to fit the foreground. Without it the whole rectangle is pasted. |

| Output | Type | Description |
|---|---|---|
| `image` | IMAGE | The background with the foreground on top. |
| `mask_image` | IMAGE | Where the foreground ended up: a black and white picture the size of the background, white = foreground (its alpha after offset, scale and opacity). Connect it to Save Image to save the mask separately. |
| `mask` | MASK | The same as a MASK (1 = foreground), for nodes that take a mask. |

### PromptGen Refine Mask (shrink + feather)

Cleans up the edge of a mask: shrinks it by `shrink_px` pixels (default 2) to get rid of fringes and halos, then softens it by `feather_px` (default 1). Use it on the MASK of an AI background remover such as RMBG, or on Color Key's `alpha`, before Composite Image. The mask should be 1 for the subject; turn on `invert` for a mask that is 1 for the background (Load Image's MASK). Output: `mask`, 1 = the subject.

## Making VR180 videos from mono videos

The VR180 nodes turn ordinary (mono) videos into 180° 3D side-by-side videos for VR headsets. They need a depth map for every frame. Use ComfyUI's built-in **Depth Anything 3** nodes for that (recommended), or another depth node.

### Set up Depth Anything 3

Recent versions of ComfyUI have Depth Anything 3 nodes built in (**Load Depth Anything 3**, **Run Depth Anything 3** and **Render Depth Anything 3**, in the *image/geometry estimation* category). If you can't find them, update ComfyUI (for the Windows portable version, run `update\update_comfyui.bat`) and restart.

1. Download a model from [Comfy-Org/Depth-Anything-3 on Hugging Face](https://huggingface.co/Comfy-Org/Depth-Anything-3/tree/main/geometry_estimation). For VR180, use **Metric-Large**, because it gives depth in metres, which is what makes the 3D look the right size:
   - [`depth_anything_3_metric_large.safetensors`](https://huggingface.co/Comfy-Org/Depth-Anything-3/blob/main/geometry_estimation/depth_anything_3_metric_large.safetensors) (recommended)
   - [`depth_anything_3_mono_large.safetensors`](https://huggingface.co/Comfy-Org/Depth-Anything-3/blob/main/geometry_estimation/depth_anything_3_mono_large.safetensors) (relative depth, also has a sky mask)
   - `depth_anything_3_base.safetensors` and `depth_anything_3_small.safetensors` (smaller and faster, relative depth)
2. Put it in `ComfyUI/models/geometry_estimation/`. For the Windows portable version: `C:\ComfyUI_windows_portable\ComfyUI\models\geometry_estimation\`. Create the folder if it doesn't exist.
3. Restart ComfyUI, or press **R** in the browser to refresh the model lists.

More about the models in [ComfyUI's Depth Anything 3 tutorial](https://docs.comfy.org/tutorials/utility/depth-anything-3) and the [Depth Anything 3 project](https://github.com/ByteDance-Seed/Depth-Anything-3).

On **Run Depth Anything 3**, leave `mode` on **mono**. `resolution` (default 504) is the size the model works at. Higher gives more detail in the depth but is slower. If you change it, set the same value as `da3_resolution` in the VR180 advanced settings. Depth Anything 3 looks at each frame on its own, so the depth can flicker a little. If it bothers you, raise `temporal_smoothing` in the VR180 advanced settings a bit (0.3-0.6), or use a Video Depth Anything custom node (search for it in ComfyUI Manager), which is made for video, with `depth_format` set to `disparity map, near = white`.

### Field of view (hfov_deg) and size

`hfov_deg` is an angle in degrees, not a focal length in mm. It's how wide the original camera saw from left to right. In the headset the video is spread over that many degrees of the 180° dome, so it decides how big everything looks. The default of 65° is about a 28 mm lens on full frame (or the main camera of most phones). For a 16:9 video that's about 65° wide and 40° high.

Match the real lens as well as you can, otherwise the size looks wrong: with too large a value people look like giants, with too small a value like dolls, and the 3D depth no longer fits the size. A smaller value gives a smaller window that looks farther away. A telephoto shot (35°, about 58 mm) really does cover only a small part of your view.

| Lens (full frame, or 35 mm equivalent) | `hfov_deg` |
|---|---|
| 14 mm | 104° |
| 18 mm | 90° |
| 24 mm | 74° |
| 28 mm | 65° |
| 35 mm | 54° |
| 50 mm | 40° |
| 58 mm | 35° |
| 85 mm | 24° |

If you know the lens in mm, you can also leave `hfov_deg` alone and set `focal_length_mm` and `sensor` on the [VR180 Advanced Settings](#promptgen-vr180-advanced-settings) node. For phones, use the 35 mm equivalent focal length (often listed as "26 mm" or similar) with the full frame sensor. Zoomed shots have a longer focal length than the camera's main lens.

**Checking the size:** find a shot with a person or a door at a known distance, and change `hfov_deg` until it looks life-size in the headset. `fov_scale` in the advanced settings is a fudge factor on top (1.1 = 10% bigger).

**Strength and IPD:** `ipd_mm` (advanced settings, default 64) is the full distance between your eyes; each eye is moved by half of it. To make the 3D weaker or stronger, change `strength` on the main node instead (0.5 = half, 2 = double), and leave the IPD at your real eye distance.

### Steps

Load the example workflow [`workflows/mono_to_vr180_sbs.json`](workflows/mono_to_vr180_sbs.json) (drag it onto ComfyUI), or build it:

```
Batch Video Loader ── frames ──► Run Depth Anything 3 ◄── Load Depth Anything 3 (Metric-Large)
     │  │  │  │                          │
     │  │  │  └── frames ──────────┐     └── da3_geometry ──┐
     │  │  │                       ▼                        ▼
     │  │  │                  Depth to VR180 Stereo ◄───────┘ ── preview ──► Preview Image
     │  │  │                       │
     │  │  │                     stereo
     │  │  │                       ▼
     │  │  └──── fps ─────► Save VR180 Video  ──► output/vr180/<name>_180_LR.mp4
     │  └─────── audio ───►        ▲
     └────────── name ────────────┘
```

1. Set the loader's `folder` to your folder of mono videos and `index` to 0.
2. On **Depth to VR180 Stereo**, set `hfov_deg` to your camera's field of view, see [Field of view](#field-of-view-hfov_deg-and-size). If you don't know it, 65° is a good start for phone and action-camera-like footage. Leave `depth_format` on `DA3 Metric-Large raw` when you use the Metric-Large model.
3. Pick an output `resolution`. A 1280 pixel tall 16:9 video at 65° has about 31 pixels per degree, more than even the 7680x3840 preset (21), which the info text on the node shows, so a big preset such as `5760x2880` or `7680x3840` is worth it: each eye is rendered fresh, so more output pixels means sharper eyes, not upscaling blur.
4. For a quick test, set the loader's `max_frames` to about 30 and queue once. Look at the **preview** (left eye on the left) and the info text on the stereo node. Watch the test clip in your headset.
5. Adjust if needed: things look too big or too small, change `fov_scale`. The 3D is too strong or too weak, change `strength`. For artifacts, see [Finding artifacts](#finding-artifacts).
6. Set `max_frames` back to 0 and click **Queue all videos** on the loader. Every video in the folder becomes a `<name>_180_LR.mp4` in `output/vr180/`.

### Several videos into one VR180 video

Load [`workflows/mono_to_vr180_sbs_combined.json`](workflows/mono_to_vr180_sbs_combined.json). It is the workflow above with a [Video List Loader](#promptgen-video-list-loader) instead of the Batch Video Loader, and a [Join Videos](#promptgen-join-videos) node after the save node:

```
Video List Loader ── frames ──► ... ──► Depth to VR180 Stereo ── stereo ──► Save VR180 Video ── path ──┐
     │  └── index, total ─────────────────────────────────────────────────────────────────────────► Join Videos ──► output/vr180/joined_00001_180_LR.mp4
```

1. Type your videos into the loader, one per line, in the order they should play. To cut the start or end of a clip, pick it under the list, click **✂ Trim…** and set the in and out frames (keys `I` and `O`).
2. Click **▶ Render & join all videos**. Each run makes one clip in `output/vr180/clips/`; the last run joins them into one video in `output/vr180/`.

Every video is rendered with the same settings, so they fit together. Each run only holds one video in memory, so a long edit needs no more memory than its longest clip.


### Finding artifacts

Set the loader's `max_frames` to a few frames, pick a `preview_frame` that shows the problem, connect a Preview Image to the stereo node's `debug` output (the example workflow has one), and try the `debug_view`s:

| `debug_view` | What to look for |
|---|---|
| `anaglyph (red/cyan)` | Both eyes in one picture (red = left, cyan = right). With red/cyan glasses you can check the 3D on the monitor. Without them: far things should line up, near things should have colour fringes that get wider the nearer they are. |
| `left eye`, `right eye` | One eye at full size. Easier to zoom into than the side-by-side preview. |
| `no stereo (projection only)` | Both eyes with no shift. If something looks wrong here, it's the field of view (`hfov_deg`, `fov_scale`), not the depth. |
| `depth (near = white)` | The depth as the node uses it, after scaling, sky removal, dilation and blur. Check that it's smooth, that the edges sit on the edges of things in the picture, and that the sky is black. Noise or holes here show up as wobble in the result. |
| `shift map` | How far each pixel is shifted: blue is none, red the most. One very red spot means a few depth pixels are much too near: raise `near_outlier_percent` or `min_depth_m` in the advanced settings. |
| `left minus right` | Where the eyes differ. Should look like outlines around near objects, fading out with distance. Repeated outlines next to each other are echoes: use method **ray march**. |

Common fixes (settings marked * are on the VR180 Advanced Settings node):
- **Echoes or contour lines next to outlines:** use method* **ray march** (the default).
- **A halo of the foreground (hair, edges) left on the background:** raise `depth_dilate_px`* to 2-4. If the depth edges are blurry in the `depth` view, also raise the `resolution` on Run Depth Anything 3 (for example 1008) and set the same `da3_resolution`*.
- **Background smeared sideways next to near objects:** that's the stretching this method uses instead of hole filling. Lower `strength` to make it narrower.
- **Everything feels too strong or too weak:** change `strength`. Check the nearest and median depth in the info text: if they don't look like real distances, the depth format or `da3_resolution` is wrong.
- **The edges of the picture dent or bulge:** turn `straight_edges`* on (the default).
- **Wobble or flicker between frames:** raise `temporal_smoothing`*, or use a video depth model.

### Keeping the original as one eye

By default both eyes are made from the depth: each is moved by half the IPD, so the stretching at the edges of near objects is shared between them and is as small as it can be. Set `keep_original_eye` to **left** (or **right**) to keep the original picture, pixel for pixel, as that eye and make only the other eye from the depth. The 3D is just as strong, because the other eye is moved by the full IPD.

That's good when the original must stay untouched (for example a sharp, carefully graded video, or text and faces you don't want to warp), and the eye you look with most then sees the real picture. The downside is that all the stretching lands in one eye and is twice as wide there. If it bothers you, lower `strength` a bit or raise `depth_dilate_px`. With **straight_edges** on, the kept eye's frame is exactly the original frame.

### VR180 photos

Everything above works for a single image too. Use **Load Image** (or the Batch Image Loader for a folder) instead of the video loader, the same Depth Anything 3 nodes, and **Save VR180 Image** instead of Save VR180 Video. The example workflow [`workflows/mono_to_vr180_image.json`](workflows/mono_to_vr180_image.json) is set up for that. The `preview` output of the stereo node is also the full side-by-side picture, so you can check it before saving.

---

## Making flat videos from VR180 videos

[VR180 to Flat](#promptgen-vr180-to-flat) and [Batch VR180 Video to Flat](#promptgen-batch-vr180-video-to-flat) go the other way: from a 180° 3D video or photo to a normal flat one of one eye, plus a depth map from comparing the two eyes. Use them to make a normal version of a VR180 video, to get depth for compositing or relighting, or to make a new VR180 version with different settings (connect `depth` to Depth to VR180 Stereo with `depth_format` **metric depth (meters)**, and set the stereo node's `hfov_deg` to the flat node's `hfov_deg`).

### Steps (video)

Load [`workflows/vr180_to_flat_video.json`](workflows/vr180_to_flat_video.json):

```
Batch VR180 Video to Flat ── image ─────────► Create Video ──► Save Video (HQ)  ──► output/flat/<name>.mp4
   │  │  │                └─ depth_preview ─► Create Video ──► Save Video (HQ)  ──► output/flat_depth/<name>.mp4
   │  │  └── fps (both), audio (flat only) ──────┘
   │  └───── name ──────────────────────────────────────────► filename (both)
```

1. Set the loader's `folder` to your folder of VR180 videos.
2. Check `layout` and `projection`. Most files named `_180_LR` are `side by side (left | right)` with `half equirectangular`. If the eyes look like round circles, use `fisheye`.
3. Choose the view: `hfov_deg` (90 is wide, 65 is like a phone), `yaw_deg` and `pitch_deg`, and the output `width` and `height`. A 5760x2880 VR180 video has 16 pixels per degree; a 1920 px wide picture at 90° needs about 17 at its centre, so 1920x1080 at 90° uses all the detail there is. A bigger output just looks softer.
4. Set `max_frames` to about 30 and queue once. Look at the flat and depth videos. The info on the node says how much of the picture passed the left/right check and the nearest and median distances: check that those look right. If they're all too near or too far, `ipd_mm` is wrong (or the eyes are swapped: try the other `layout`).
5. Set `max_frames` back to 0 (or do the video in parts, see the memory note on the node) and click **Queue all videos**.

For a photo, load [`workflows/vr180_to_flat_image.json`](workflows/vr180_to_flat_image.json): Load Image ► VR180 to Flat ► Save Image for the picture and for the depth.

### Good depth from the two eyes

Comparing the eyes gives real distances (no guessing like a single-picture depth model), but it needs detail to compare, and it can't see what only one eye sees.

- **Plain areas** (white walls, clear sky) have nothing to match. Those get the depth of their surroundings. Sky with no texture comes out far, which is usually right.
- **Edges of near objects:** the background next to them is seen by one eye only. It's filled from the background beside it.
- **Speckles:** raise `smoothness` (2-4). Flicker in videos: raise `temporal_smoothing` (0.3-0.6).
- **Missing near objects** (a hand close to the camera comes out far): lower `min_depth_m`.
- **Finer depth:** raise `depth_resolution` (1440 or 1920). Time and memory grow fast, so also lower `chunk_size`.
- **Everything is wrong or noisy:** the eyes may be swapped (try the other `layout`), or the video isn't from a real stereo camera with parallel lenses. Converted or AI-made VR180 videos often have both eyes shifted the same way, which this can't measure. Eyes that are a little higher or lower than each other (a badly aligned rig) also make matching worse.
- **Better depth:** you can also run Depth Anything 3 on the flat `image` for sharper edges, and use this node's metric depth to check its scale.

---

## Example workflows

### 1. Generate a folder of prompts

```
Line List (subjects) ──► 1 ┐
Line List (places)   ──► 2 ┴► Template ──► Show / Save Text (prefix "promptgen/before/")
                                   │
                                   └──► Ollama Rewrite ──► Show / Save Text (prefix "promptgen/after/")
Counter (prefix "prompt") ── name ──► filename of both save nodes
```

1. Add two or more **Line List** nodes with your snippets and connect them to inputs `1`, `2`, ... of a **Template** node.
2. Write your template, for example `The {1} sat on the {2}`, and set the Template's seed control to *randomize*.
3. Optionally connect the Template's `prompt` to **Ollama Rewrite** and write your instruction.
4. Add a **Show / Save Text** node for each text you want to keep, with `save_to_file` on and a prefix such as `promptgen/before/` or `promptgen/after/`.
5. Add a **Counter** with `auto_increment` on and connect its `name` to each save node's `filename`.
6. Set the batch count (for example 50) and queue. You get `output/promptgen/after/prompt_0001.txt` to `prompt_0050.txt`.

### 2. Make an image from each saved prompt

```
Batch Text Loader (folder "promptgen/after") ── text ──► CLIP Text Encode ──► KSampler ──► VAE Decode ──► Save Image
                                    └──────── name ──► Save Settings (filename) ◄── image ──┘
```

1. Add a **Batch Text Loader**, set `folder` to the folder from workflow 1 (for example `promptgen/after`), and set `index` to 0.
2. Connect `text` to the `text` input of CLIP Text Encode (positive). Build the rest of your usual image workflow.
3. Optionally add **Save Settings**: connect VAE Decode's image to `image`, the loader's `name` to `filename` and its `text` to `positive_prompt`, so every image gets a matching settings `.json`.
4. Click **Queue all files** on the Batch Text Loader. One image is made for each prompt file.

### 3. Turn a folder of mono videos into VR180 videos

[`workflows/mono_to_vr180_sbs.json`](workflows/mono_to_vr180_sbs.json). See [Making VR180 videos from mono videos](#making-vr180-videos-from-mono-videos).

To turn a list of videos into **one** VR180 video, use [`workflows/mono_to_vr180_sbs_combined.json`](workflows/mono_to_vr180_sbs_combined.json). See [Several videos into one VR180 video](#several-videos-into-one-vr180-video).

### 4. Save a video at high quality

[`workflows/save_video_high_quality.json`](workflows/save_video_high_quality.json)

```
Batch Video Loader ── frames, fps, audio ──► Create Video (codec: none) ──► Save Video (High Quality)
         └──────────────── name ──────────────────────────────────────────► filename
```

Replace the loader with whatever makes your frames (for example a video model and VAE Decode). Keep Create Video's `codec` on **none**.

### 5. Load a numbered text file and its image together

[`workflows/paired_text_and_image.json`](workflows/paired_text_and_image.json)

```
Paired Filenames ── folder_a, filename_a ──► Load Text File ── text ──► Show / Save Text
        └────────── folder_b, filename_b ──► Load Image File ── image ──► Preview Image
```

1. On **Paired Filenames**, set `folder_a`, `prefix_a` and `extension_a` for the text files (for example `promptgen/prompts`, `prompt`, `.txt`) and the `_b` fields for the images (for example `promptgen/images`, `image`, `.png`).
2. Set `queue_from` and `queue_to` to the numbers you want, then click **Queue range**. Each run loads `prompt_000N.txt` and `image_000N.png` with the same N.
3. Replace Show / Save Text and Preview Image with whatever needs the text and the image.

### 6. Turn a photo into a VR180 photo

[`workflows/mono_to_vr180_image.json`](workflows/mono_to_vr180_image.json)

```
Load Image ──► Run Depth Anything 3 ◄── Load Depth Anything 3 (Metric-Large)
     │                │
     └─ image ──► Depth to VR180 Stereo ◄── da3_geometry
                      │
                   stereo ──► Save VR180 Image ──► output/vr180/vr180_00001_180_LR.png
```

Set `hfov_deg` on the stereo node to the photo's field of view. See [VR180 photos](#vr180-photos).

### 7. Turn a folder of VR180 videos into flat videos with depth

[`workflows/vr180_to_flat_video.json`](workflows/vr180_to_flat_video.json). See [Making flat videos from VR180 videos](#making-flat-videos-from-vr180-videos).

### 8. Turn a VR180 photo into a flat photo with depth

[`workflows/vr180_to_flat_image.json`](workflows/vr180_to_flat_image.json)

```
Load Image (a _180_LR photo) ──► VR180 to Flat ── image ─────────► Save Image (flat/flat)
                                       ├───────── depth_preview ─► Save Image (flat/depth)
                                       └───────── other_eye ─────► Preview Image
```

### 9. Remake images from saved settings files

[`workflows/load_settings_rerun.json`](workflows/load_settings_rerun.json)

```
Load Settings ── positive_prompt / negative_prompt ──► CLIP Text Encode (x2) ──┐
      ├──────── seed, steps, cfg, sampler_name, scheduler, denoise ──────────► KSampler ──► VAE Decode ──► Save Image
      ├──────── width, height ──► Empty Latent Image ─────────────────────────┘
      └──────── json ──► Get Setting (loras.0.name)
```

1. Set `folder` on **Load Settings** to where Save Settings wrote its files. With Save Settings' default prefix that is `promptgen`, the default. Set `index` to 0.
2. Pick your checkpoint in Load Checkpoint. The model the file was made with is on the `model` output and in the file itself; Load Settings doesn't switch models for you.
3. Click **Queue all settings files**. One image is made for each settings file, with its own prompt, seed and sampler settings.
4. To redo a single image, type its name in `filename` (for example `prompt_0007`) and queue once.

### 10. Make a video of part of a big picture and paste it back

[`workflows/crop_video_composite.json`](workflows/crop_video_composite.json)

```
Load Image (+ mask) ──► Crop for Video ── crop ────────────────► MiniMax H3 ──► VAE Decode ──┐
                              └──── crop_info ──────────────────────────────► Composite Video Frames
                                                                                      │ frames
                                                     VAE Decode Audio ── audio ──► Create Video ──► Save Video
```

1. Load your picture and paint over the part to animate in the mask editor, or set the box on Crop for Video.
2. In your H3 workflow, connect `crop` to H3's image input and set H3's width and height as usual.
3. The example has an orange stand-in where H3's VAE Decode goes. Put Composite Video Frames between your VAE Decode and Create Video; the audio stays connected as before.
4. Queue. Save Video (or Save Video (High Quality)) saves the composited video.

### 11. Warp, cut out and paste a picture onto another

[`workflows/trapezium_warp.json`](workflows/trapezium_warp.json)

```
Load Image (background) ───────────────────────────────────────────────────┐
Load Image (foreground on white) ──► Trapezium Warp ──► Color Key ── image ──► Composite Image ──► Preview Image
                                     (top 120%)    │               └ alpha ──┘
                                                   └──► Preview Image (warped foreground)
```

1. Pick a background and a foreground on plain white, then queue.
2. The foreground is warped first. Where it gets narrower the gaps are filled with its edge colour, which is white, so Color Key removes them along with the rest of the background.
3. Move the foreground with `x_offset` / `y_offset` and resize it with `scale` on Composite Image. Raise `shrink_px` on Color Key if a white fringe shows.
4. The mask of where the foreground ended up is saved too, by the Save mask node (`output/composite/mask_00001_.png`).

### 12. Cut out a person with AI and paste them onto another picture

[`workflows/person_cutout_composite.json`](workflows/person_cutout_composite.json)

```
Load Image (background) ─────────────────────────────────────────────────────────────┐
Load Image (person) ──► Trapezium Warp ──► Remove Background (RMBG) ── IMAGE ─────────► Composite Image ──► Preview Image
                                                   ├── MASK ──► Refine Mask ── mask ──┘
                                                   └── MASK_IMAGE ──► Preview Image (check the mask)
```

For people this works much better than Color Key: an AI model finds the person whatever the background is, including hair. It needs the **ComfyUI-RMBG** node pack: in ComfyUI Manager open Custom Nodes Manager, search for `ComfyUI-RMBG` (by 1038lab), install it and restart ComfyUI. The RMBG-2.0 model (about 900 MB) downloads itself the first time you queue.

1. Pick a background and a photo of a person, then queue.
2. If a halo of the old background shows around the person, raise `shrink_px` on Refine Mask. `refine_foreground` is on in RMBG, which also cleans the colours along the edge.
3. Move and resize the person with `x_offset`, `y_offset` and `scale` on Composite Image. The person's mask, placed the same way, is saved by the Save mask node.
4. Other models in the RMBG node: `BEN2` is also good for people, `INSPYRENET` is a fallback. RMBG-2.0 is free for non-commercial use only; use BEN2 or the BiRefNet (RMBG) node for commercial work.

---

## Troubleshooting

- **New nodes or fields don't show up:** fully restart ComfyUI (close the console window too) and refresh the browser with Ctrl+F5. After an update that changes a node's fields, delete the old node and add it again.
- **The counter doesn't go up:** check that `auto_increment` is on.
- **The Ollama model list is empty:** start Ollama, then press **R** in ComfyUI.
- **The rewrite contains the model's reasoning:** leave `thinking` off.
- **Run Depth Anything 3 is missing or the model list is empty:** update ComfyUI, put the model in `models/geometry_estimation/` and press **R**. See [Set up Depth Anything 3](#set-up-depth-anything-3).
- **ComfyUI runs out of RAM on a long video:** set `max_frames` on the Batch Video Loader (see Memory under [Batch Video Loader](#promptgen-batch-video-loader)).
- **CUDA out of memory while saving a VR180 video:** lower `chunk_size` in the VR180 advanced settings to 1, or pick a smaller resolution.
- **"Could not start the encoder":** the NVIDIA encoders need an NVIDIA card with current drivers, and `h264_nvenc` can't go above 4096 px wide. Pick `h265 (libx265)` instead. For the audio, PCM only works in mkv or mov.
- **The headset shows the video flat or as two pictures:** check the file name ends in `_180_LR` (keep `add_180_LR_suffix` on), or choose "180° SBS" in the player.
- **The 3D looks too strong, too weak, or the wrong size:** see step 5 of [Making VR180 videos](#steps).

---

## Development

```
comfyui-promptgen/
  __init__.py              entry point ComfyUI loads (node list, web folder, routes)
  promptgen/
    __init__.py            node registry: node IDs and display names
    comfy.py               the only module that touches ComfyUI (output folder, logging, GPU, progress bar)
    routes.py              /promptgen/count_files, used by the "Queue all ..." buttons
    core/                  plain Python (+ PyTorch/PyAV for video), no ComfyUI imports, fully tested
      templating.py        {1}, {2} ... filling
      filenames.py         name cleaning, prefix + filename, safe saving
      counting.py          shared auto-increment and batch stepping (in memory only)
      random_values.py     seeded random numbers (Random Float), also recomputed by settings.py
      textfiles.py         finding files for the batch loaders, reading .txt files
      images.py            reading an image file into image + mask arrays
      perspective.py       Trapezium Warp: fake perspective with edge-pixel fill (PyTorch grid_sample)
      compositing.py       Color Key (colour -> antialiased alpha, shrink, despill), Refine Mask, Composite Image
      video.py             reading/writing video with PyAV, encoder settings, VR180 MP4 metadata
      vr180.py             mono + depth -> VR180 side by side (PyTorch, backward sampling)
      settings.py          collects prompts, samplers, models, LoRAs and resolution for the JSON, reads it back
      ollama_client.py     Ollama HTTP client
    nodes/                 thin ComfyUI node classes
      text.py              Line List, Template, Show / Save Text
      counter.py           Counter
      random_float.py      Random Float
      batch.py             Batch Text Loader, Batch Image Loader (shared base class), Random Image Loader
      settings.py          Save Settings, Load Settings, Get Setting
      ollama.py            Ollama Rewrite
      video.py             Batch Video Loader, Depth to VR180 Stereo (+ advanced settings, old version),
                           Save VR180 Video, Save Video (HQ)
      perspective.py       Trapezium Warp
      compositing.py       Color Key, Refine Mask, Composite Image
      common.py            shared node pieces
  js/                      frontend scripts (common.js holds shared helpers)
  workflows/               example workflows
  tests/                   pytest tests
```

Run the tests (no ComfyUI needed):

```
pip install pytest numpy pillow torch av
pytest
```

Node IDs (`PromptGenCounter`, ...) and input names are part of saved workflows. Don't rename them.

## License

MIT, see [LICENSE](LICENSE).
