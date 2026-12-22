"""Live dashboard and controller. Only the owner thread touches Tk widgets."""

import json
import queue
import secrets
import threading
import time
from argparse import Namespace
from pathlib import Path

import link
import queueing


def row(name, state):
    status = state["state"]
    if status in ("rechecking", "offline", "pairing", "invalid"):
        detail = {
            "rechecking": "Awaiting a fresh reading",
            "offline": "Check power and network",
            "pairing": "Check the session invite",
            "invalid": "Check both versions",
        }[status]
        return name, status.title(), "—", "—", "—", detail
    gpu = state["gpu"] or "—"
    if state["vram"] is not None:
        gpu += f"  {state['vram'] / 1024:.1f} GiB free"
    work = " + ".join(state.get("running", []))
    if not work:
        work = (
            "Stage " + str(state["part"] + 1)
            if type(state.get("part")) is int
            else "Media on"
            if state["media"]
            else "—"
        )
    system = "macOS" if state["system"] == "Darwin" else state["system"]
    return (
        f"{name}  /  {system}",
        status.title(),
        f"{state['load']}%",
        f"{state['available'] / 1024:.1f} / {state['total'] / 1024:.1f} GiB",
        gpu,
        work,
    )


def job(op, paths, parent, cluster, prefer):
    """Use private output folders and the same settings as the CLI."""
    training = op in ("demo", "train")
    if op not in ("demo", "train", "check", "pack", "encode", "frames"):
        raise ValueError("Unknown job.")
    if op != "demo" and not paths:
        raise ValueError("Choose an input.")
    paths = [Path(p) for p in paths]
    device = (
        "auto"
        if (training and prefer == "Training")
        or (op == "encode" and prefer == "Encoding")
        else "cpu"
    )
    run = time.strftime("%Y%m%d-%H%M%S") + "-" + op + "-" + secrets.token_hex(3)
    return Namespace(
        op=op,
        files=paths,
        folder=paths[0] if paths else None,
        csv=paths[0] if paths else None,
        fps=30,
        chunk=8,
        device=device,
        trials=None,
        shards="auto" if training else None,
        cluster=cluster,
        remote_only=False,
        continue_run=None,
        out=Path(parent) / run,
    )


def open_window(worker, run_jobs):
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
    except ImportError:
        return False
    try:
        root = tk.Tk()
    except tk.TclError:
        return False
    root.title("Cable Compute")
    root.configure(bg="#101c29")
    root.minsize(900, 510)
    heading = tk.Frame(root, bg="#101c29")
    heading.pack(fill="x", padx=22, pady=(20, 15))
    tk.Label(
        heading,
        text="Cable Compute",
        font=("TkDefaultFont", 19, "bold"),
        fg="#eaf3fc",
        bg="#101c29",
    ).pack(side="left")
    stamp = tk.StringVar(value="Checking paired helpers…")
    tk.Label(heading, textvariable=stamp, fg="#72ebc3", bg="#101c29").pack(side="right")
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(
        "Treeview",
        rowheight=39,
        background="#142232",
        fieldbackground="#142232",
        foreground="#dae9f7",
        borderwidth=0,
    )
    style.configure(
        "Treeview.Heading",
        background="#223448",
        foreground="#c5daeb",
        padding=(5, 9),
        relief="flat",
    )
    columns = (
        "Computer",
        "Status",
        "CPU",
        "RAM free / total",
        "GPU",
        "Worker activity",
    )
    table = tk.Frame(root, bg="#142232")
    table.pack(fill="both", expand=True, padx=22)
    grid = ttk.Treeview(
        table, columns=columns, show="headings", height=6, selectmode="none"
    )
    for name, size in zip(columns, (188, 114, 70, 165, 155, 190)):
        grid.heading(name, text=name, anchor="w")
        grid.column(name, width=size, anchor="w", minwidth=65)
    grid.tag_configure("ready", foreground="#72ebc3")
    grid.tag_configure("busy", foreground="#9ccaff")
    grid.tag_configure("wait", foreground="#ffd394")
    table_scroll = ttk.Scrollbar(table, command=grid.yview)
    grid.configure(yscrollcommand=table_scroll.set)
    table_scroll.pack(side="right", fill="y")
    grid.pack(fill="both", expand=True)
    bar = tk.Frame(root, bg="#101c29")
    bar.pack(fill="x", padx=22, pady=(15, 0))
    shared = tk.BooleanVar(value=False)
    tk.Checkbutton(
        bar,
        text="Include paired helpers",
        variable=shared,
        bg="#101c29",
        fg="#eaf3fc",
        activebackground="#101c29",
        activeforeground="#72ebc3",
        selectcolor="#223448",
    ).pack(side="left")
    tk.Label(bar, text="Prefer GPU for", bg="#101c29", fg="#abc2da").pack(
        side="left", padx=(28, 8)
    )
    preference = ttk.Combobox(
        bar, values=("Training", "Encoding", "CPU only"), state="readonly", width=12
    )
    preference.current(0)
    preference.pack(side="left")
    tk.Label(
        bar,
        text="New runs use a fresh folder in the location you choose.",
        bg="#101c29",
        fg="#abc2da",
    ).pack(side="right")
    active = set()
    buttons = {"Training": [], "Files": []}
    notes = {}
    completed = queue.Queue()

    def start(op, name, lane):
        if lane in active:
            return
        paths = []
        if op == "frames":
            folder = filedialog.askdirectory(
                title="Folder of ordered RGB PNGs for a 30 fps movie", mustexist=True
            )
            if not folder:
                return
            paths = [folder]
        elif op == "train":
            csv = filedialog.askopenfilename(
                title="Headerless numeric CSV with a final 0 or 1 label",
                filetypes=[("CSV", "*.csv")],
            )
            if not csv:
                return
            paths = [csv]
        elif op != "demo":
            paths = filedialog.askopenfilenames(title="Choose inputs for " + name)
            if not paths:
                return
        parent = filedialog.askdirectory(
            title="Where should the new run folder go?", mustexist=True
        )
        if not parent:
            return
        peers = {}
        if shared.get():
            try:
                peers = link.peers()
            except (ValueError, OSError, TypeError):
                messagebox.showerror(
                    "Pairing", "Check your saved sessions before sharing."
                )
                return
            if not peers:
                messagebox.showinfo(
                    "No helpers",
                    "Pair a helper in menu 3, or clear Include paired helpers for local work.",
                )
                return
            if not messagebox.askyesno(
                "Share inputs?",
                name
                + " can send input data to any of these paired helpers. Continue only if you trust them with these files.\n\n"
                + ", ".join(sorted(peers)),
                default="no",
            ):
                return
        args = job(op, paths, parent, bool(peers), preference.get())
        active.add(lane)
        preference.configure(state="disabled")
        for button in buttons[lane]:
            button.configure(state="disabled")
        notes[lane].set(name + " running   /   " + args.out.name)

        def run():
            try:
                run_jobs(args, worker, peers)
                result = json.loads((args.out / "summary.json").read_bytes())
                used = result["used"]
                remote = sum(v for k, v in used.items() if k != "main")
                detail = f"main {used.get('main', 0)}   /   helpers {remote}"
                completed.put(
                    (
                        lane,
                        name + " finished   /   " + detail + "   /   " + args.out.name,
                        None,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - always release the UI slot
                completed.put(
                    (lane, name + " stopped   /   " + args.out.name, str(exc))
                )

        threading.Thread(target=run, daemon=False).start()

    for lane, actions in [
        ("Training", [("demo", "Try sample"), ("train", "Train CSV")]),
        (
            "Files",
            [
                ("check", "Check video"),
                ("encode", "Encode video"),
                ("frames", "Join PNGs"),
                ("pack", "Compress"),
            ],
        ),
    ]:
        strip = tk.Frame(root, bg="#142232")
        strip.pack(fill="x", padx=22, pady=(9, 0))
        tk.Label(
            strip, text=lane, width=10, anchor="w", bg="#142232", fg="#72ebc3"
        ).pack(side="left", padx=12)
        for op, name in actions:
            button = ttk.Button(
                strip,
                text=name,
                command=lambda op=op, name=name, lane=lane: start(op, name, lane),
            )
            button.pack(side="left", padx=(0, 6), pady=10)
            buttons[lane].append(button)
        notes[lane] = tk.StringVar(value="Ready")
        tk.Label(
            strip,
            textvariable=notes[lane],
            bg="#142232",
            fg="#eaf3fc",
            wraplength=380,
            justify="left",
        ).pack(side="left", padx=8)

    def results():
        while not completed.empty():
            lane, text, error = completed.get_nowait()
            active.discard(lane)
            notes[lane].set(text)
            for button in buttons[lane]:
                button.configure(state="normal")
            if not active:
                preference.configure(state="readonly")
            if error is not None:
                messagebox.showerror("Job stopped", error)
        root.after(200, results)

    def close():
        if active:
            messagebox.showinfo(
                "Work in progress",
                "Let the active jobs finish before closing this window.",
            )
        else:
            root.destroy()

    root.protocol("WM_DELETE_WINDOW", close)
    root.after(200, results)
    tk.Label(
        root,
        text="Cluster activity    /    Readings refresh every five seconds after the last check",
        fg="#abc2da",
        bg="#101c29",
    ).pack(anchor="w", padx=22, pady=17)
    stop = threading.Event()
    updates = queue.Queue()

    def monitor():
        try:
            for states in queueing.watch(worker):
                updates.put(states)
                if stop.wait(5):
                    break
        except (ValueError, OSError, RuntimeError):
            updates.put(None)

    def refresh():
        try:
            states = updates.get_nowait()
        except queue.Empty:
            root.after(200, refresh)
            return
        for item in grid.get_children():
            grid.delete(item)
        if states is None:
            stamp.set("Check your saved sessions and reopen the dashboard")
            return
        ready = 0
        for name, state in states.items():
            color = state["state"] if state["state"] in ("busy", "ready") else "wait"
            grid.insert("", tk.END, values=row(name, state), tags=(color,))
            ready += int(color == "ready")
        stamp.set(
            f"{ready} ready    /    {len(states)} machines    /    {time.strftime('%H:%M:%S')}"
        )
        root.after(200, refresh)

    threading.Thread(target=monitor, daemon=True).start()
    root.after(100, refresh)
    try:
        root.mainloop()
    finally:
        stop.set()
    return True
