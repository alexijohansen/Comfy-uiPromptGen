// Video List Loader: a player on the node. Pick a clip from the list, play it, and set its in and out points.
// The buttons write '| in m:ss.mmm | out m:ss.mmm' into that clip's line (see parse_video_list in
// promptgen/core/video_join.py), so the times are saved with the workflow like any other text.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { NODES, chain, getWidget, notify, redraw } from "./common.js";

const PLAYER_HEIGHT = 380;

// ---- the list text (same rules as the Python parser) ------------------------------------------

function clipLines(text) {
    // [{ line: index in text.split("\n"), path, label }]
    const clips = [];
    String(text ?? "").split(/\r?\n/).forEach((raw, line) => {
        const trimmed = raw.trim();
        if (!trimmed || trimmed.startsWith("#")) return;
        const path = trimmed.split("|")[0].trim();
        const label = path.replace(/^["']|["']$/g, "").split(/[\\/]/).pop();
        clips.push({ line, path, label });
    });
    return clips;
}

function parseTime(text) {
    const parts = String(text).trim().replace(/s$/, "").split(":");
    if (parts.length < 1 || parts.length > 3 || parts.some((p) => p.trim() === "")) return null;
    let seconds = 0;
    for (const part of parts) {
        const value = Number(part);
        if (!Number.isFinite(value) || value < 0) return null;
        seconds = seconds * 60 + value;
    }
    return seconds;
}

export function formatTime(seconds) {
    const ms = Math.round(seconds * 1000);
    const h = Math.floor(ms / 3600000);
    const m = Math.floor((ms % 3600000) / 60000);
    const s = ((ms % 60000) / 1000).toFixed(3).padStart(6, "0");
    return h ? `${h}:${String(m).padStart(2, "0")}:${s}` : `${m}:${s}`;
}

// in / out times written on one line: { in: seconds | null, out: seconds | null }
function readTimes(lineText) {
    const times = { in: null, out: null };
    for (const part of lineText.split("|").slice(1)) {
        const match = part.trim().match(/^(in|out)\s+(.+)$/i);
        if (match) times[match[1].toLowerCase()] = parseTime(match[2]);
    }
    return times;
}

// The line with its in / out parts replaced (other parts, like frame numbers, are kept).
function writeTimes(lineText, times) {
    const parts = lineText.split("|").map((p) => p.trim());
    const kept = parts.slice(1).filter((p) => !/^(in|out)\s/i.test(p));
    // Frame numbers stay; in / out win over them when the video is loaded.
    const out = [parts[0], ...kept];
    if (times.in !== null) out.push(`in ${formatTime(times.in)}`);
    if (times.out !== null) out.push(`out ${formatTime(times.out)}`);
    return out.join(" | ");
}

// ---- the player ---------------------------------------------------------------------------

function el(tag, props = {}, style = {}) {
    const node = document.createElement(tag);
    Object.assign(node, props);
    Object.assign(node.style, style);
    return node;
}

function button(text, title, onClick) {
    const b = el("button", { textContent: text, title }, {
        padding: "2px 6px", fontSize: "12px", cursor: "pointer", flex: "1 1 auto",
        background: "var(--comfy-input-bg, #222)", color: "var(--input-text, #ddd)",
        border: "1px solid var(--border-color, #555)", borderRadius: "4px",
    });
    b.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        onClick();
    });
    return b;
}

function addPlayer(node) {
    const videosWidget = getWidget(node, "videos");
    if (!videosWidget) return;

    const root = el("div", {}, { display: "flex", flexDirection: "column", gap: "4px", width: "100%",
                                 height: "100%", fontSize: "12px", color: "var(--input-text, #ddd)" });
    const pickRow = el("div", {}, { display: "flex", gap: "4px" });
    const select = el("select", { title: "The clip to play and trim" }, { flex: "1 1 auto", minWidth: "0",
        background: "var(--comfy-input-bg, #222)", color: "var(--input-text, #ddd)" });
    pickRow.append(select);
    const video = el("video", { controls: true, preload: "metadata", muted: false },
                     { width: "100%", flex: "1 1 auto", minHeight: "120px", background: "#000", objectFit: "contain" });
    const buttons = el("div", {}, { display: "flex", gap: "3px", flexWrap: "wrap" });
    const info = el("div", { textContent: "Pick a clip to play it." }, { opacity: 0.8, whiteSpace: "pre-wrap" });
    root.append(pickRow, video, buttons, info);

    const state = { clips: [], fps: 30, src: "" };

    const lines = () => String(videosWidget.value ?? "").split(/\r?\n/);
    const current = () => state.clips[Number(select.value)];
    const frame = (t) => Math.round(t * state.fps);
    const snap = (t) => frame(t) / state.fps;

    function times() {
        const clip = current();
        return clip ? readTimes(lines()[clip.line] ?? "") : { in: null, out: null };
    }

    function showInfo(extra = "") {
        const t = times();
        const parts = [`in ${t.in === null ? "start" : formatTime(t.in)}`, `out ${t.out === null ? "end" : formatTime(t.out)}`];
        if (t.out !== null) {
            const length = t.out - (t.in ?? 0);
            parts.push(`length ${formatTime(length)} (${Math.round(length * state.fps)} frames)`);
        }
        const here = Number.isFinite(video.currentTime) ? `now ${formatTime(video.currentTime)} = frame ${frame(video.currentTime)}` : "";
        info.textContent = [parts.join("   "), here, extra].filter(Boolean).join("\n");
    }

    function setTimes(t) {
        const clip = current();
        if (!clip) return;
        if (t.in !== null && t.out !== null && t.out <= t.in) {
            notify("warn", "Trim", "The out point must be after the in point.");
            return;
        }
        const all = lines();
        all[clip.line] = writeTimes(all[clip.line], t);
        videosWidget.value = all.join("\n");
        videosWidget.callback?.(videosWidget.value);
        showInfo();
        redraw(node);
    }

    function refreshList() {
        const previous = current()?.path;
        state.clips = clipLines(videosWidget.value);
        select.replaceChildren(...state.clips.map((c, i) => el("option", { value: String(i), textContent: `${i}: ${c.label}` })));
        if (!state.clips.length) {
            select.append(el("option", { value: "", textContent: "(type one video path per line above)" }));
            return;
        }
        let pick = state.clips.findIndex((c) => c.path === previous);
        if (pick < 0) pick = Math.min(Number(getWidget(node, "index")?.value ?? 0), state.clips.length - 1);
        select.value = String(Math.max(pick, 0));
        loadClip();
    }

    async function loadClip() {
        const clip = current();
        if (!clip) return;
        const query = `path=${encodeURIComponent(clip.path)}`;
        const src = api.apiURL(`/promptgen/video_file?${query}`);
        if (src === state.src) return showInfo();
        state.src = src;
        try {
            const res = await api.fetchApi(`/promptgen/video_info?${query}`);
            const data = await res.json();
            if (data.error) throw new Error(data.error);
            state.fps = data.fps || 30;
        } catch (e) {
            info.textContent = String(e?.message ?? e);
            video.removeAttribute("src");
            video.load();
            return;
        }
        video.src = src;
        video.addEventListener("loadedmetadata", () => {
            const t = times();
            if (t.in !== null) video.currentTime = t.in;
            showInfo();
        }, { once: true });
    }

    const step = (frames) => {
        video.pause();
        video.currentTime = Math.max(0, snap(video.currentTime) + frames / state.fps);
    };
    buttons.append(
        button("◀◀ 1 s", "Back 1 second", () => step(-Math.round(state.fps))),
        button("◀ 1", "Back 1 frame", () => step(-1)),
        button("1 ▶", "Forward 1 frame", () => step(1)),
        button("1 s ▶▶", "Forward 1 second", () => step(Math.round(state.fps))),
        button("Set in", "The clip starts at this frame", () => setTimes({ ...times(), in: snap(video.currentTime) })),
        button("Set out", "The clip ends just before this frame", () => setTimes({ ...times(), out: snap(video.currentTime) })),
        button("Play in→out", "Play only the part that will be used", () => {
            const t = times();
            video.currentTime = t.in ?? 0;
            video.play();
        }),
        button("Clear", "Use the whole clip again", () => setTimes({ in: null, out: null })),
    );

    video.addEventListener("timeupdate", () => {
        const t = times();
        if (t.out !== null && !video.paused && video.currentTime >= t.out) {
            video.pause();
            video.currentTime = t.out;
        }
        showInfo();
    });
    video.addEventListener("error", () => {
        if (!video.getAttribute("src")) return;
        showInfo("This browser can't play this file (often H.265, .mkv or .avi). The loader can still read it: " +
                 "trim it by typing '| in m:ss | out m:ss' on its line, or convert it to H.264 MP4 to use the player.");
    });
    select.addEventListener("change", loadClip);
    // Keyboard shortcuts in the player must not trigger ComfyUI's own (e.g. Delete removes the node).
    root.addEventListener("keydown", (e) => e.stopPropagation());

    const widget = node.addDOMWidget("clip_player", "promptgen_player", root, {
        serialize: false,
        getMinHeight: () => PLAYER_HEIGHT,
        getMaxHeight: () => PLAYER_HEIGHT * 3,
    });
    widget.serialize = false; // keeps the saved widget values unchanged

    // Rebuild the clip list when the text changes (typed, pasted or loaded with a workflow).
    let timer = null;
    const later = () => {
        clearTimeout(timer);
        timer = setTimeout(refreshList, 400);
    };
    const original = videosWidget.callback;
    videosWidget.callback = function () {
        const result = original?.apply(this, arguments);
        later();
        return result;
    };
    videosWidget.inputEl?.addEventListener("input", later);
    node.promptgenRefreshPlayer = refreshList;
    setTimeout(refreshList, 0);

    const [w, h] = node.size;
    node.setSize([Math.max(w, 460), Math.max(h, node.computeSize()[1])]);
}

app.registerExtension({
    name: "promptgen.videoTrim",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODES.videoList) return;
        chain(nodeType, "onNodeCreated", function () {
            addPlayer(this);
        });
        // A loaded workflow sets the text after the node is created.
        chain(nodeType, "onConfigure", function () {
            setTimeout(() => this.promptgenRefreshPlayer?.(), 0);
        });
    },
});
