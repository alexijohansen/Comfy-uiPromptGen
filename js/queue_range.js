// Paired Filenames: "Queue range" button. Queues one run for every number from queue_from to queue_to.
// Each run is sent with its own number and auto_increment off, so the backend uses exactly that number
// (no counting state involved). Afterwards auto_increment is restored and the number shows queue_to + 1.
import { app } from "../../scripts/app.js";
import { NODES, chain, getWidget, notify, redraw } from "./common.js";

const TITLE = "Queue range";
const MAX_RUNS = 10000; // a typo like 1..100000 shouldn't flood the queue

function setValue(node, widget, value) {
    widget.value = value;
    widget.callback?.(value);
}

async function queueRange(node) {
    const number = getWidget(node, "current_number");
    const autoIncrement = getWidget(node, "auto_increment");
    const from = Number(getWidget(node, "queue_from")?.value ?? 1);
    const to = Number(getWidget(node, "queue_to")?.value ?? from);
    if (!number || !autoIncrement) return;
    if (to < from) {
        notify("warn", TITLE, `queue_to (${to}) is smaller than queue_from (${from}).`);
        return;
    }
    const count = to - from + 1;
    if (count > MAX_RUNS) {
        notify("warn", TITLE, `${count} runs is more than the limit of ${MAX_RUNS}. Split the range.`);
        return;
    }
    notify("info", TITLE, `Queueing ${count} run(s), numbers ${from}-${to}.`);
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
        if (nodeData.name !== NODES.pairedFilenames) return;
        chain(nodeType, "onNodeCreated", function () {
            const widget = this.addWidget("button", TITLE, null, () => queueRange(this));
            widget.serialize = false; // keeps the saved widget values unchanged
        });
    },
});
