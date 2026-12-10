// "Queue range" button on the Counter, Paired Filenames and the Batch Image Loader. Queues one run for every
// number from queue_from to queue_to.
// Paired Filenames / Batch Image Loader: each run is sent with its own number and auto_increment off, so the
// backend uses exactly that number (no counting state involved). Afterwards auto_increment is restored and the
// number widget shows queue_to + 1.
// Counter: each run is stamped with its number in the hidden "job" input (like the Video List Loader's
// "Render & join" button), so the number widget and auto_increment are left alone while queueing and several
// ranges can wait in the queue without mixing.
import { app } from "../../scripts/app.js";
import { NODES, chain, countFiles, getWidget, hideInput, notify, redraw } from "./common.js";

const TITLE = "Queue range";
const MAX_RUNS = 10000; // a typo like 1..100000 shouldn't flood the queue

// node ID -> the widget that holds the number, and (for folder loaders) what to count in the folder
const NODE_SETTINGS = {
    [NODES.counter]: { numberWidget: "current_number", label: "numbers", stamp: true },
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

async function queueRange(node, { numberWidget, label, kind, stamp }) {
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
    if (stamp) {
        await queueStamped(node, number, autoIncrement, from, to);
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

let stamping = false; // one range at a time, so each queued run gets the right number

// Counter: queue from..to through the normal Run path (so seeds with "control after generate" and other
// auto_increment nodes move on every run, as with a batch), and add {"number": n} to this node's hidden "job"
// input in each prompt that is sent. The backend then uses exactly n.
async function queueStamped(node, number, autoIncrement, from, to) {
    if (stamping) {
        notify("warn", TITLE, "Still queueing the previous range. Click again when it is done.");
        return;
    }
    stamping = true;
    try {
        await stampRange(node, number, autoIncrement, from, to);
    } finally {
        stamping = false;
    }
}

async function stampRange(node, number, autoIncrement, from, to) {
    let probe;
    try {
        probe = await app.graphToPrompt();
    } catch (e) {
        notify("error", TITLE, String(e?.message ?? e));
        return;
    }
    const id = String(node.id);
    const isMe = ([key, n]) => n?.class_type === NODES.counter && (key === id || key.endsWith(`:${id}`));
    const key = Object.entries(probe?.output ?? {}).find(isMe)?.[0];
    if (!key) {
        notify("warn", TITLE, "This Counter is bypassed or muted.");
        return;
    }
    const count = to - from + 1;
    notify("info", TITLE, `Queueing ${count} run(s), numbers ${from}-${to}.`);
    let current = from;
    const hadOwn = Object.prototype.hasOwnProperty.call(app, "graphToPrompt");
    const original = app.graphToPrompt;
    app.graphToPrompt = async function (...args) {
        const prompt = await original.apply(this, args);
        const entry = prompt?.output?.[key];
        if (entry?.class_type === NODES.counter) entry.inputs.job = JSON.stringify({ number: current });
        return prompt;
    };
    let queued = 0;
    try {
        for (; current <= to; current++) {
            if ((await app.queuePrompt(0, 1)) === false) break; // refused, e.g. a missing input: the frontend shows why
            queued++;
        }
    } catch (e) {
        notify("error", TITLE, String(e?.message ?? e));
    } finally {
        if (hadOwn) app.graphToPrompt = original;
        else delete app.graphToPrompt;
        // With auto_increment on, the field shows the number after the last queued run, so a plain Run carries on.
        if (autoIncrement.value !== false && queued) setValue(node, number, from + queued);
        redraw(node);
    }
    if (queued < count) notify("warn", TITLE, `Stopped after ${queued} of ${count} run(s).`);
}

app.registerExtension({
    name: "promptgen.queueRange",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        const settings = NODE_SETTINGS[nodeData.name];
        if (!settings) return;
        chain(nodeType, "onNodeCreated", function () {
            if (settings.stamp) hideInput(this, "job");
            const widget = this.addWidget("button", TITLE, null, () => queueRange(this, settings));
            widget.serialize = false; // keeps the saved widget values unchanged
        });
    },
});
