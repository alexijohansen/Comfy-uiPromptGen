// Batch Text / Image / Video Loader and Load Settings: "Queue all files" / "images" / "videos" button. Counts the
// files left in the folder (from index to the end) and queues that many runs.
// Video List Loader: "Render & join all videos" always starts at the first video and queues one run per video;
// Join Videos joins them on the last run. No need to touch index or auto_increment.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { NODES, chain, countFiles, getWidget, notify } from "./common.js";

// node ID -> what the button counts (matches KINDS in promptgen/routes.py)
const BUTTONS = {
    [NODES.batchText]: { kind: "text", title: "Queue all files", noun: "files" },
    [NODES.batchImage]: { kind: "images", title: "Queue all images", noun: "images" },
    [NODES.batchVideo]: { kind: "videos", title: "Queue all videos", noun: "videos" },
    [NODES.batchVR180ToFlat]: { kind: "videos", title: "Queue all videos", noun: "videos" },
    [NODES.loadSettings]: { kind: "settings", title: "Queue all settings files", noun: "files" },
    // counts the lines of its list instead of a folder (same rules as parse_video_list in promptgen/core/video_join.py)
    [NODES.videoList]: { list: "videos", title: "▶ Render & join all videos", noun: "videos", fromStart: true },
};

function countLines(text) {
    return String(text ?? "")
        .split(/\r?\n/)
        .map((line) => line.trim())
        .filter((line) => line && !line.startsWith("#")).length;
}

async function renderAll(node, { list, title, noun }) {
    const total = countLines(getWidget(node, list)?.value);
    if (!total) {
        notify("warn", title, "Type one video path per line first.");
        return;
    }
    const set = (name, value) => {
        const widget = getWidget(node, name);
        if (widget && widget.value !== value) {
            widget.value = value;
            widget.callback?.(value);
        }
    };
    set("index", 0);
    set("auto_increment", true);
    set("when_done", "stop");
    // Let the backend forget where it counted to, so the first run really loads the first video.
    try {
        await api.fetchApi(`/promptgen/reset_counter?kind=video_list&node=${encodeURIComponent(String(node.id))}`);
    } catch (e) {
        console.warn("[PromptGen] reset_counter", e);
    }
    notify("info", title, `Rendering ${total} ${noun}, one run each. They are joined after the last one.`);
    await app.queuePrompt(0, total);
}

async function queueAll(node, { kind, list, title, noun }) {
    if (getWidget(node, "auto_increment")?.value === false) {
        notify("warn", title, `Turn auto_increment on first, or every run loads the same ${noun.slice(0, -1)}.`);
        return;
    }
    const index = Number(getWidget(node, "index")?.value ?? 0);
    let total;
    try {
        total = list
            ? countLines(getWidget(node, list)?.value)
            : await countFiles(getWidget(node, "folder")?.value ?? "", kind);
    } catch (e) {
        notify("error", title, String(e.message ?? e));
        return;
    }
    const remaining = getWidget(node, "when_done")?.value === "start over" ? total : total - index;
    if (remaining <= 0) {
        notify("warn", title, `All ${total} ${noun} are done. Set index back to 0 to start again.`);
        return;
    }
    notify("info", title, `Queueing ${remaining} run(s), ${noun} ${index + 1}-${index + remaining} of ${total}.`);
    await app.queuePrompt(0, remaining);
}

app.registerExtension({
    name: "promptgen.queueAllFiles",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        const button = BUTTONS[nodeData.name];
        if (!button) return;
        chain(nodeType, "onNodeCreated", function () {
            const widget = this.addWidget("button", button.title, null, () => (button.fromStart ? renderAll : queueAll)(this, button));
            widget.serialize = false; // keeps the saved widget values unchanged
        });
    },
});
