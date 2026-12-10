// Video List Loader: trimming. The node shows the clip list with each clip's in / out points and a "Trim"
// button. The button opens a large trim editor: a big player, a timeline you can click and drag, frame and
// second steps, keyboard shortcuts, and fields where you type the exact frame or time of the in and out
// points. The editor writes '| in m:ss.mmm | out m:ss.mmm' into that clip's line (see parse_video_list in
// promptgen/core/video_join.py), so the times are saved with the workflow like any other text.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { NODES, chain, getWidget, notify, redraw } from "./common.js";

const NODE_PANEL_HEIGHT = 110;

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
    for (const part of String(lineText ?? "").split("|").slice(1)) {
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

// ---- small DOM helpers ----------------------------------------------------------------------

function el(tag, props = {}, style = {}, children = []) {
    const node = document.createElement(tag);
    Object.assign(node, props);
    Object.assign(node.style, style);
    node.append(...children);
    return node;
}

const INPUT_STYLE = {
    background: "var(--comfy-input-bg, #222)", color: "var(--input-text, #ddd)",
    border: "1px solid var(--border-color, #555)", borderRadius: "4px",
};

function button(text, title, onClick, style = {}) {
    const b = el("button", { textContent: text, title }, {
        ...INPUT_STYLE, padding: "4px 10px", fontSize: "13px", cursor: "pointer", ...style,
    });
    b.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        onClick();
    });
    return b;
}

function numberBox(title) {
    return el("input", { type: "number", min: 0, step: 1, title },
              { ...INPUT_STYLE, width: "90px", fontSize: "15px", padding: "3px" });
}

function timeBox(title) {
    return el("input", { type: "text", title }, { ...INPUT_STYLE, width: "110px", fontSize: "15px", padding: "3px" });
}

// ---- the trim editor (one at a time, on top of everything) ----------------------------------

// list: { clips(), times(i), setTimes(i, t) -> bool, index, onClose() }
function openTrimEditor(list, startIndex) {
    document.getElementById("promptgen-trim-editor")?.remove();

    const state = { index: -1, fps: 30, frames: 0, frame: 0, src: "", rangeEnd: null };

    const overlay = el("div", { id: "promptgen-trim-editor", tabIndex: -1 }, {
        position: "fixed", inset: "0", zIndex: "10000", background: "rgba(0,0,0,0.75)",
        display: "flex", alignItems: "center", justifyContent: "center", outline: "none",
    });
    const panel = el("div", {}, {
        width: "min(96vw, 1800px)", height: "94vh", display: "flex", flexDirection: "column", gap: "8px",
        padding: "12px", boxSizing: "border-box", background: "var(--comfy-menu-bg, #1b1b1b)",
        color: "var(--input-text, #ddd)", border: "1px solid var(--border-color, #555)", borderRadius: "8px",
        fontSize: "13px", fontFamily: "sans-serif",
    });
    overlay.append(panel);

    // header: clip picker, previous / next, close
    const select = el("select", { title: "The clip to trim" },
                      { ...INPUT_STYLE, flex: "1 1 auto", minWidth: "0", fontSize: "14px", padding: "4px" });
    const header = el("div", {}, { display: "flex", gap: "6px", alignItems: "center" }, [
        el("b", { textContent: "Trim clip" }, { fontSize: "15px", marginRight: "6px" }),
        button("◀ Prev clip", "Previous clip in the list (Page Up)", () => pickClip(state.index - 1)),
        select,
        button("Next clip ▶", "Next clip in the list (Page Down)", () => pickClip(state.index + 1)),
        button("Close ✕", "Close (Esc). Changes are saved in the list right away.", close),
    ]);

    const video = el("video", { preload: "auto", playsInline: true }, {
        flex: "1 1 auto", minHeight: "0", width: "100%", background: "#000", objectFit: "contain",
        borderRadius: "4px", cursor: "pointer",
    });

    // timeline: whole clip, used part highlighted, in / out markers, playhead
    const track = el("div", { title: "Click or drag to move. Mouse wheel: 1 frame (Shift: 1 second)." }, {
        position: "relative", height: "44px", background: "#2a2a2a", borderRadius: "4px", cursor: "pointer",
        userSelect: "none", flex: "0 0 auto", overflow: "hidden", touchAction: "none",
    });
    const ticks = el("canvas", {}, { position: "absolute", left: "0", top: "0", width: "100%", height: "100%" });
    const used = el("div", {}, { position: "absolute", top: "0", bottom: "0", background: "rgba(80,160,255,0.35)" });
    const marker = (color) => el("div", {}, { position: "absolute", top: "0", bottom: "0", width: "3px",
                                              marginLeft: "-1px", background: color });
    const inMark = marker("#4caf50");
    const outMark = marker("#f44336");
    const head = el("div", {}, { position: "absolute", top: "0", bottom: "0", width: "2px", marginLeft: "-1px",
                                 background: "#fff", boxShadow: "0 0 3px #000" });
    track.append(ticks, used, inMark, outMark, head);

    // transport row
    const nowFrame = numberBox("Current frame. Type a number and press Enter to go there.");
    const nowTime = timeBox("Current time (m:ss.mmm or seconds). Type and press Enter to go there.");
    const totalLabel = el("span", {}, { opacity: 0.8 });
    const playBtn = button("▶ Play", "Play / pause (Space)", togglePlay, { minWidth: "84px" });
    const transport = el("div", {}, { display: "flex", gap: "6px", alignItems: "center", flexWrap: "wrap" }, [
        button("|◀ Start", "Go to the first frame (Home)", () => seekFrame(0)),
        button("◀◀ 1 s", "Back 1 second (Shift+←)", () => stepFrames(-Math.round(state.fps))),
        button("◀ 10", "Back 10 frames (Ctrl+←)", () => stepFrames(-10)),
        button("◀ 1", "Back 1 frame (← or ,)", () => stepFrames(-1)),
        playBtn,
        button("1 ▶", "Forward 1 frame (→ or .)", () => stepFrames(1)),
        button("10 ▶", "Forward 10 frames (Ctrl+→)", () => stepFrames(10)),
        button("1 s ▶▶", "Forward 1 second (Shift+→)", () => stepFrames(Math.round(state.fps))),
        button("End ▶|", "Go to the last frame (End)", () => seekFrame(state.frames - 1)),
        el("span", { textContent: "Frame" }, { marginLeft: "12px" }), nowFrame,
        el("span", { textContent: "Time" }), nowTime, totalLabel,
    ]);

    // in / out rows
    function pointRow(which, color) {
        const frameInput = numberBox(`Frame number of the ${which} point. Type and press Enter.`);
        const timeInput = timeBox(`Time of the ${which} point (m:ss.mmm or seconds). Type and press Enter.`);
        const note = el("span", {}, { opacity: 0.75 });
        const key = which === "in" ? "I" : "O";
        const row = el("div", {}, { display: "flex", gap: "6px", alignItems: "center", flexWrap: "wrap" }, [
            el("b", { textContent: which === "in" ? "In" : "Out" }, { color, width: "32px" }),
            button(`Set ${which} here (${key})`, which === "in" ? "The clip starts at the current frame"
                                                             : "The clip ends just before the current frame",
                   () => setPoint(which, state.frame), { minWidth: "130px" }),
            button(`Go to ${which}`, `Jump to the ${which} point (Shift+${key})`, () => goToPoint(which)),
            el("span", { textContent: "Frame" }, { marginLeft: "8px" }), frameInput,
            el("span", { textContent: "Time" }), timeInput,
            button("Reset", which === "in" ? "Start at the beginning of the video" : "End at the end of the video",
                   () => setPoint(which, null)),
            note,
        ]);
        const commit = (frame) => {
            if (frame === null || !Number.isFinite(frame)) {
                message.textContent = `Couldn't read that ${which} value.`;
                return refresh();
            }
            setPoint(which, frame);
        };
        const fromFrame = () => commit(frameInput.value === "" ? null : Math.round(Number(frameInput.value)));
        const fromTime = () => {
            const t = parseTime(timeInput.value);
            commit(t === null ? null : Math.round(t * state.fps));
        };
        frameInput.addEventListener("change", fromFrame);
        timeInput.addEventListener("change", fromTime);
        return { row, frameInput, timeInput, note };
    }
    const inRow = pointRow("in", "#4caf50");
    const outRow = pointRow("out", "#f44336");

    const summary = el("div", {}, { opacity: 0.85, fontSize: "14px" });
    const message = el("div", {}, { color: "#f0a040", whiteSpace: "pre-wrap" });
    const help = el("div", {
        textContent: "Keys: Space play/pause · ← → 1 frame · Ctrl+← → 10 frames · Shift+← → 1 second · " +
                     "I / O set in / out · Shift+I / Shift+O go to in / out · Home / End · " +
                     "L play in→out · Page Up / Down other clip · Esc close. The frame at 'out' is not used.",
    }, { opacity: 0.6, fontSize: "12px" });
    const bottom = el("div", {}, { display: "flex", gap: "8px", alignItems: "center", flexWrap: "wrap" }, [
        button("▶ Play in→out", "Play only the part that will be used (L)", playRange),
        button("Clear in and out", "Use the whole clip again", () => {
            message.textContent = "";
            if (list.setTimes(state.index, { in: null, out: null })) refresh();
        }),
        summary,
    ]);

    panel.append(header, video, track, transport, inRow.row, outRow.row, bottom, message, help);
    document.body.append(overlay);

    // ---- frames and times ----
    const timeOf = (frame) => frame / state.fps;
    // Seek to the middle of the frame, so the browser shows exactly that frame.
    const seekTimeOf = (frame) => (frame + 0.5) / state.fps;
    const lastFrame = () => Math.max(state.frames - 1, 0);
    const clampFrame = (f) => Math.max(0, Math.min(lastFrame(), Math.round(f)));
    const frameAt = (time) => clampFrame(Math.floor(time * state.fps + 1e-6));

    function points() {
        // in / out as frame numbers (null = start / end of the video)
        const t = list.times(state.index);
        return { in: t.in === null ? null : Math.round(t.in * state.fps),
                 out: t.out === null ? null : Math.round(t.out * state.fps) };
    }

    function seekFrame(frame) {
        if (!state.frames) return;
        video.pause();
        state.rangeEnd = null;
        state.frame = clampFrame(frame);
        if (video.getAttribute("src")) video.currentTime = seekTimeOf(state.frame);
        refresh();
    }

    function stepFrames(n) {
        seekFrame(state.frame + n);
    }

    function setPoint(which, frame) {
        const p = points();
        if (frame !== null) frame = Math.max(0, Math.min(state.frames, Math.round(frame)));
        // in at the first frame / out after the last frame = no point
        if (which === "in" && frame === 0) frame = null;
        if (which === "out" && frame !== null && frame >= state.frames) frame = null;
        p[which] = frame;
        const start = p.in ?? 0;
        const end = p.out ?? state.frames;
        if (end <= start) {
            message.textContent = which === "in" ? "The in point must be before the out point."
                                                 : "The out point must be after the in point.";
            return refresh();
        }
        message.textContent = "";
        list.setTimes(state.index, { in: p.in === null ? null : timeOf(p.in),
                                     out: p.out === null ? null : timeOf(p.out) });
        fillSelect();
        refresh();
    }

    function goToPoint(which) {
        const p = points();
        if (which === "in") seekFrame(p.in ?? 0);
        else seekFrame((p.out ?? state.frames) - 1); // the last frame that is used
    }

    function togglePlay() {
        if (!video.getAttribute("src")) return;
        if (video.paused) {
            state.rangeEnd = null;
            video.play();
        } else video.pause();
    }

    function playRange() {
        if (!video.getAttribute("src")) return;
        const p = points();
        state.frame = p.in ?? 0;
        video.currentTime = seekTimeOf(state.frame);
        video.play();
        state.rangeEnd = p.out;
    }

    // ---- drawing ----
    function drawTicks() {
        const w = track.clientWidth, h = track.clientHeight;
        if (!w || !state.frames) return;
        ticks.width = w;
        ticks.height = h;
        const ctx = ticks.getContext("2d");
        ctx.clearRect(0, 0, w, h);
        const seconds = state.frames / state.fps;
        const every = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600].find((s) => (w / seconds) * s >= 70) ?? 600;
        ctx.fillStyle = "rgba(255,255,255,0.5)";
        ctx.font = "10px sans-serif";
        for (let s = 0; s <= seconds; s += every) {
            const x = Math.round((s / seconds) * w);
            ctx.fillRect(x, h - 12, 1, 12);
            ctx.fillText(formatTime(s).replace(/\.000$/, ""), x + 3, h - 3);
        }
        if (w / state.frames >= 4) { // one small tick per frame when there is room
            ctx.fillStyle = "rgba(255,255,255,0.2)";
            for (let f = 0; f < state.frames; f++) ctx.fillRect(Math.round((f / state.frames) * w), 0, 1, 5);
        }
    }

    function setField(input, value) {
        if (document.activeElement !== input) input.value = value;
    }

    function refresh() {
        const n = Math.max(state.frames, 1);
        const pct = (f) => `${(f / n) * 100}%`;
        const p = points();
        const start = p.in ?? 0;
        const end = p.out ?? state.frames;
        used.style.left = pct(start);
        used.style.width = pct(end - start);
        inMark.style.left = pct(start);
        outMark.style.left = pct(end);
        head.style.left = pct(state.frame + 0.5);
        playBtn.textContent = video.paused ? "▶ Play" : "❚❚ Pause";

        setField(nowFrame, String(state.frame));
        setField(nowTime, formatTime(timeOf(state.frame)));
        totalLabel.textContent = state.frames
            ? `of ${state.frames} frames (${formatTime(timeOf(state.frames))}) at ${Math.round(state.fps * 1000) / 1000} fps`
            : "";
        for (const [row, value, isOut] of [[inRow, p.in, false], [outRow, p.out, true]]) {
            const frame = value ?? (isOut ? state.frames : 0);
            setField(row.frameInput, String(frame));
            setField(row.timeInput, formatTime(timeOf(frame)));
            row.note.textContent = value === null ? (isOut ? "(end of the video)" : "(start of the video)")
                : isOut ? `last frame used: ${frame - 1}` : "";
        }
        summary.textContent = state.frames
            ? `Used: frames ${start} to ${end - 1}  =  ${end - start} frames, ${formatTime(timeOf(end - start))}`
            : "";
    }

    // ---- loading a clip ----
    function fillSelect() {
        const clips = list.clips();
        select.replaceChildren(...clips.map((c, i) => {
            const t = list.times(i);
            const mark = t.in !== null || t.out !== null ? "   ✂ trimmed" : "";
            return el("option", { value: String(i), textContent: `${i}: ${c.label}${mark}` });
        }));
        select.value = String(state.index);
    }

    async function pickClip(index) {
        const clips = list.clips();
        if (!clips.length) return;
        index = Math.max(0, Math.min(clips.length - 1, index));
        video.pause();
        state.index = index;
        list.index = index;
        fillSelect();
        message.textContent = "";
        const query = `path=${encodeURIComponent(clips[index].path)}`;
        const src = api.apiURL(`/promptgen/video_file?${query}`);
        state.src = src;
        state.frames = 0;
        state.frame = 0;
        video.removeAttribute("src");
        video.load();
        refresh();
        try {
            const res = await api.fetchApi(`/promptgen/video_info?${query}`);
            const data = await res.json();
            if (data.error) throw new Error(data.error);
            if (state.src !== src) return; // another clip was picked meanwhile
            state.fps = data.fps || 30;
            state.frames = data.frames || 0;
        } catch (e) {
            if (state.src === src) message.textContent = String(e?.message ?? e);
            return;
        }
        video.addEventListener("loadedmetadata", () => {
            if (state.src !== src) return;
            if (!state.frames && Number.isFinite(video.duration)) state.frames = Math.round(video.duration * state.fps);
            drawTicks();
            seekFrame(points().in ?? 0);
        }, { once: true });
        video.src = src;
        drawTicks();
        refresh();
    }

    // ---- events ----
    let raf = 0;
    function followPlayback() {
        if (video.paused) return;
        state.frame = frameAt(video.currentTime);
        if (state.rangeEnd !== null && state.frame >= state.rangeEnd) {
            seekFrame(state.rangeEnd - 1);
            return;
        }
        refresh();
        raf = requestAnimationFrame(followPlayback);
    }
    video.addEventListener("play", () => {
        cancelAnimationFrame(raf);
        raf = requestAnimationFrame(followPlayback);
        refresh();
    });
    video.addEventListener("pause", () => {
        cancelAnimationFrame(raf);
        refresh();
    });
    video.addEventListener("click", togglePlay);
    video.addEventListener("error", () => {
        if (!video.getAttribute("src")) return;
        message.textContent = "This browser can't play this file (often H.265, .mkv or .avi). You can still type " +
            "the in and out frames or times below, or convert the file to H.264 MP4 to see it here.";
    });

    function seekFromPointer(e) {
        const r = track.getBoundingClientRect();
        const x = Math.max(0, Math.min(r.width - 1, e.clientX - r.left));
        seekFrame(Math.floor((x / r.width) * state.frames));
    }
    track.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        track.setPointerCapture(e.pointerId);
        seekFromPointer(e);
        const move = (ev) => seekFromPointer(ev);
        const up = () => {
            track.removeEventListener("pointermove", move);
            track.removeEventListener("pointerup", up);
            track.removeEventListener("pointercancel", up);
        };
        track.addEventListener("pointermove", move);
        track.addEventListener("pointerup", up);
        track.addEventListener("pointercancel", up);
    });
    track.addEventListener("wheel", (e) => {
        e.preventDefault();
        const n = e.shiftKey ? Math.round(state.fps) : 1;
        stepFrames(e.deltaY > 0 || e.deltaX > 0 ? n : -n);
    }, { passive: false });

    nowFrame.addEventListener("change", () => {
        const f = Math.round(Number(nowFrame.value));
        if (nowFrame.value !== "" && Number.isFinite(f)) seekFrame(f);
        else refresh();
    });
    nowTime.addEventListener("change", () => {
        const t = parseTime(nowTime.value);
        if (t !== null) seekFrame(Math.floor(t * state.fps + 1e-6));
        else refresh();
    });
    select.addEventListener("change", () => pickClip(Number(select.value)));

    function onKey(e) {
        // ComfyUI must not see these keys (Delete would remove the node, Space would pan, ...).
        e.stopPropagation();
        const t = e.target;
        const typing = t instanceof HTMLInputElement || t instanceof HTMLSelectElement;
        if (e.key === "Escape") {
            e.preventDefault();
            if (typing) {
                refresh();
                t.blur();
                overlay.focus();
            } else close();
            return;
        }
        if (typing) {
            if (e.key === "Enter") {
                e.preventDefault();
                t.blur(); // fires 'change', which applies the value
                overlay.focus();
            }
            return;
        }
        const big = Math.round(state.fps);
        const action = {
            " ": togglePlay,
            "arrowleft": () => stepFrames(e.shiftKey ? -big : e.ctrlKey || e.metaKey ? -10 : -1),
            "arrowright": () => stepFrames(e.shiftKey ? big : e.ctrlKey || e.metaKey ? 10 : 1),
            ",": () => stepFrames(-1),
            ".": () => stepFrames(1),
            "home": () => seekFrame(0),
            "end": () => seekFrame(state.frames - 1),
            "i": () => (e.shiftKey ? goToPoint("in") : setPoint("in", state.frame)),
            "o": () => (e.shiftKey ? goToPoint("out") : setPoint("out", state.frame)),
            "l": playRange,
            "pageup": () => pickClip(state.index - 1),
            "pagedown": () => pickClip(state.index + 1),
        }[e.key.toLowerCase()];
        if (action) {
            e.preventDefault();
            action();
        }
    }
    overlay.addEventListener("keydown", onKey);
    for (const type of ["keyup", "keypress"]) overlay.addEventListener(type, (e) => e.stopPropagation());
    // Buttons keep the keyboard on the editor, so Space doesn't press the last clicked button again.
    panel.addEventListener("click", (e) => {
        if (e.target instanceof HTMLButtonElement) overlay.focus();
    });
    overlay.addEventListener("pointerdown", (e) => {
        if (e.target === overlay) close();
    });
    window.addEventListener("resize", drawTicks);

    function close() {
        cancelAnimationFrame(raf);
        video.pause();
        video.removeAttribute("src");
        video.load();
        window.removeEventListener("resize", drawTicks);
        overlay.remove();
        list.onClose?.();
    }

    overlay.focus();
    pickClip(startIndex);
}

// ---- the panel on the node ------------------------------------------------------------------

function addTrimPanel(node) {
    const videosWidget = getWidget(node, "videos");
    if (!videosWidget) return;

    const root = el("div", {}, { display: "flex", flexDirection: "column", gap: "4px", width: "100%",
                                 height: "100%", fontSize: "12px", color: "var(--input-text, #ddd)" });
    const select = el("select", { title: "The clip to trim" }, { ...INPUT_STYLE, flex: "1 1 auto", minWidth: "0" });
    const trimBtn = button("✂ Trim…", "Open the trim editor: big player, exact frames and times",
                           () => open(), { flex: "0 0 auto", fontWeight: "bold" });
    const info = el("div", { textContent: "Type one video path per line above." },
                    { opacity: 0.8, whiteSpace: "pre-wrap", overflow: "hidden", flex: "1 1 auto" });
    root.append(el("div", {}, { display: "flex", gap: "4px" }, [select, trimBtn]), info);

    const lines = () => String(videosWidget.value ?? "").split(/\r?\n/);
    let clips = [];

    const list = {
        index: 0,
        clips: () => clips,
        times: (i) => (clips[i] ? readTimes(lines()[clips[i].line]) : { in: null, out: null }),
        setTimes(i, t) {
            const clip = clips[i];
            if (!clip) return false;
            const all = lines();
            all[clip.line] = writeTimes(all[clip.line], t);
            videosWidget.value = all.join("\n");
            videosWidget.callback?.(videosWidget.value);
            clips = clipLines(videosWidget.value);
            redraw(node);
            return true;
        },
        onClose() {
            refreshList();
            select.value = String(list.index);
            showInfo();
        },
    };

    function showInfo() {
        const i = Number(select.value);
        const clip = clips[i];
        if (!clip) {
            info.textContent = "Type one video path per line above.";
            return;
        }
        const t = list.times(i);
        const trimmed = clips.filter((_, j) => {
            const x = list.times(j);
            return x.in !== null || x.out !== null;
        }).length;
        info.textContent = `in ${t.in === null ? "start" : formatTime(t.in)}    ` +
            `out ${t.out === null ? "end" : formatTime(t.out)}\n` +
            `${clips.length} clip(s), ${trimmed} trimmed. ✂ Trim… opens the big editor.`;
    }

    function refreshList() {
        const previous = clips[Number(select.value)]?.path;
        clips = clipLines(videosWidget.value);
        select.replaceChildren(...clips.map((c, i) => el("option", { value: String(i), textContent: `${i}: ${c.label}` })));
        if (!clips.length) {
            select.append(el("option", { value: "", textContent: "(no videos yet)" }));
            return showInfo();
        }
        let pick = clips.findIndex((c) => c.path === previous);
        if (pick < 0) pick = Math.min(Number(getWidget(node, "index")?.value ?? 0), clips.length - 1);
        select.value = String(Math.max(pick, 0));
        showInfo();
    }

    function open() {
        clips = clipLines(videosWidget.value);
        if (!clips.length) {
            notify("warn", "Trim", "Type one video path per line first.");
            return;
        }
        list.index = Math.min(Math.max(0, Number(select.value) || 0), clips.length - 1);
        openTrimEditor(list, list.index);
    }

    select.addEventListener("change", showInfo);
    root.addEventListener("keydown", (e) => e.stopPropagation());

    const widget = node.addDOMWidget("clip_trim", "promptgen_trim", root, {
        serialize: false,
        getMinHeight: () => NODE_PANEL_HEIGHT,
        getMaxHeight: () => NODE_PANEL_HEIGHT,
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
    node.promptgenOpenTrim = open;
    setTimeout(refreshList, 0);

    const [w, h] = node.size;
    node.setSize([Math.max(w, 400), Math.max(h, node.computeSize()[1])]);
}

app.registerExtension({
    name: "promptgen.videoTrim",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODES.videoList) return;
        chain(nodeType, "onNodeCreated", function () {
            addTrimPanel(this);
        });
        // A loaded workflow sets the text after the node is created.
        chain(nodeType, "onConfigure", function () {
            setTimeout(() => this.promptgenRefreshPlayer?.(), 0);
        });
        // Also in the node's right-click menu.
        const original = nodeType.prototype.getExtraMenuOptions;
        nodeType.prototype.getExtraMenuOptions = function (_, options) {
            const result = original?.apply(this, arguments);
            options.unshift({ content: "✂ Trim clips…", callback: () => this.promptgenOpenTrim?.() });
            return result;
        };
    },
});
