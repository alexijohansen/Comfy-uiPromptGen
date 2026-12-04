// "Queue range" button on Paired Filenames and the Batch Image Loader. Queues one run for every number
// from queue_from to queue_to. Each run is sent with its own number and auto_increment off, so the backend
// uses exactly that number (no counting state involved). Afterwards auto_increment is restored and the
// number widget shows queue_to + 1.
import { app } from "../../scripts/app.js";
import { NODES, chain, countFiles, getWidget, notify, redraw } from "./common.js";

const TITLE = "Queue range";
const MAX_RUNS = 10000; // a typo like 1..100000 shouldn't flood the queue

// node ID -> the widget that holds the number, and (for folder loaders) what to count in the folder
const NODE_SETTINGS = {
    [NODES.pairedFilenames]: { numberWidget: "current_number", label: "numbers" },
    [NODES.batchImage]: { numberWidget: "index", label: "images", kind: "images" },
};

function setValue(node, widget, value) {
    widget.value = value;
    widget.callback?.(value);
}

// For folder loaders: the last index that can be queued, or null when there is no limit.
async function lastIndex(node, kind) {
    if (getWidget(node, "when_done")?.value === "start over") return null; // wraps around: any index works
    const total = await countFiles(getWidget(node, "folder")?.value ?? "", kind);
    return total - 1;
}

async function queueRange(node, { numberWidget, label, kind }) {
    const number = getWidget(node, numberWidget);
    const autoIncrement = getWidget(node, "auto_increment");
    const from = Number(getWidget(node, "queue_from")?.value ?? 0);
    let to = Number(getWidget(node, "queue_to")?.value ?? from);
    if (!number || !autoIncrement) return;
    if (to < from) {
        notify("warn", TITLE, `queue_to (${to}) is smaller than queue_from (${from}).`);
        return;
    }
    let note = "";
    if (kind) {
        let last;
        try {
            last = await lastIndex(node, kind);
        } catch (e) {
            notify("error", TITLE, String(e?.message ?? e));
            return;
        }
        if (last !== null && from > last) {
            notify("warn", TITLE, `The folder has ${last + 1} ${label} (index 0-${last}), so index ${from} is past the end.`);
            return;
        }
        if (last !== null && to > last) {
            note = ` (the folder ends at index ${last})`;
            to = last;
        }
    }
    const count = to - from + 1;
    if (count > MAX_RUNS) {
        notify("warn", TITLE, `${count} runs is more than the limit of ${MAX_RUNS}. Split the range.`);
        return;
    }
    notify("info", TITLE, `Queueing ${count} run(s), ${label} ${from}-${to}${note}.`);
    const wasOn = autoIncrement.value !== false;
    setValue(node, autoIncrement, false);
    try {
        for (let n = from; n <= to; n++) {
            setValue(node, number, n);
            await app.queuePrompt(0, 1);
        }
    } catch (e) {
        notify("error", TITLE, String(e?.message ?? e));
    } finally {
        setValue(node, autoIncrement, wasOn);
        setValue(node, number, wasOn ? to + 1 : to);
        redraw(node);
    }
}

app.registerExtension({
    name: "promptgen.queueRange",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        const settings = NODE_SETTINGS[nodeData.name];
        if (!settings) return;
        chain(nodeType, "onNodeCreated", function () {
            const widget = this.addWidget("button", TITLE, null, () => queueRange(this, settings));
            widget.serialize = false; // keeps the saved widget values unchanged
        });
    },
});
