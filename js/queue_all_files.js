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

// One click = one batch: the workflow is read now (so later changes to strength, prefix ... don't affect it) and
// queued once per video, each run stamped with the batch and its video number. Join Videos joins each batch on its
// own, so several batches can wait in the queue.
async function renderAll(node, { list, title, noun }) {
    const total = countLines(getWidget(node, list)?.value);
    if (!total) {
        notify("warn", title, "Type one video path per line first.");
        return;
    }
    let prompt;
    try {
        prompt = await app.graphToPrompt();
    } catch (e) {
        notify("error", title, String(e?.message ?? e));
        return;
    }
    const id = String(node.id);
    const isMe = ([key, n]) => n?.class_type === NODES.videoList && (key === id || key.endsWith(`:${id}`));
    const loaderKey = Object.entries(prompt.output).find(isMe)?.[0];
    if (!loaderKey) {
        notify("warn", title, "This loader is bypassed or muted.");
        return;
    }
    const batch = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`;
    const joins = Object.entries(prompt.output).filter(([, n]) => n?.class_type === NODES.joinVideos);
    for (let index = 0; index < total; index++) {
        const output = structuredClone(prompt.output);
        output[loaderKey].inputs.job = JSON.stringify({ batch, index });
        for (const [key] of joins) output[key].inputs.batch = batch;
        try {
            await api.queuePrompt(0, { output, workflow: prompt.workflow });
        } catch (e) {
            const detail = e?.response?.error?.message ?? e?.message ?? String(e);
            notify("error", title, `Queueing video ${index + 1} failed: ${detail}`);
            return;
        }
    }
    notify("info", title, `Queued ${total} ${noun} (one run each). They are joined into one video after the last.`);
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

// Inputs only the button fills in: not shown on the node and not saved with the workflow.
function hideInput(node, name) {
    node.widgets = node.widgets?.filter((w) => w.name !== name);
    const slot = node.inputs?.findIndex((i) => i.name === name) ?? -1;
    if (slot >= 0) node.removeInput(slot);
}

app.registerExtension({
    name: "promptgen.queueAllFiles",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name === NODES.joinVideos) {
            chain(nodeType, "onNodeCreated", function () {
                hideInput(this, "batch");
            });
            return;
        }
        const button = BUTTONS[nodeData.name];
        if (!button) return;
        chain(nodeType, "onNodeCreated", function () {
            if (button.fromStart) hideInput(this, "job");
            const widget = this.addWidget("button", button.title, null, () => (button.fromStart ? renderAll : queueAll)(this, button));
            widget.serialize = false; // keeps the saved widget values unchanged
        });
    },
});
