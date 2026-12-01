import tkinter as tk
from tkinter import ttk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk
from pathlib import Path

from pcb_inference import DEFAULT_MODEL, MODELS, inspect_pcb, load_model

import csv
from tkinter import messagebox

line_running = False
active_model_name = DEFAULT_MODEL
model = load_model(active_model_name)

root = tk.Tk()
root.title("PCBai")
root.geometry("1280x720")

notebook = ttk.Notebook(root)
notebook.pack(fill="both", expand=True)

overview_tab = ttk.Frame(notebook)
inspection_tab = ttk.Frame(notebook)
sorting_tab = ttk.Frame(notebook)
statistics_tab = ttk.Frame(notebook)
plc_tab = ttk.Frame(notebook)

notebook.add(overview_tab, text="Overview")
notebook.add(inspection_tab, text="Inspection")
notebook.add(sorting_tab, text="Sorting")
notebook.add(statistics_tab, text="Statistics")
notebook.add(plc_tab, text="PLC Simulation")

#functions

def update_controls():
    overview_status.configure(text="Line running" if line_running else "Line stopped")
    start_button.configure(state="disabled" if line_running else "normal")
    stop_button.configure(state="normal" if line_running else "disabled")

    can_inspect = line_running and selected_image_path is not None
    inspect_button.configure(state="normal" if can_inspect else "disabled")


def start_line():
    global line_running

    line_running = True
    update_controls()


def stop_line():
    global line_running, sorting_job

    line_running = False

    if sorting_job is not None:
        root.after_cancel(sorting_job)
        sorting_job = None
        belt.itemconfigure(pcb, state="hidden")
        sorting_status.configure(text="Sorting interrupted by operator")

    belt.itemconfigure(gate, fill="#94A3B8")
    set_plc_signal("sensor", False)
    set_plc_signal("motor", False)
    set_plc_signal("actuator", False)
    update_controls()

def set_plc_signal(signal, active):
    plc_lights[signal].configure(
        text="ON" if active else "OFF",
        bg="#15803D" if active else "#475569",
    )

def show_pcb_image(path):
    global selected_image_path

    try:
        with Image.open(path) as image:
            preview = image.convert("RGB")
    except OSError as error:
        messagebox.showerror("Image unavailable", str(error), parent=root)
        return False

    preview.thumbnail((800, 450))
    tk_image = ImageTk.PhotoImage(preview)

    image_label.configure(image=tk_image, text="")
    image_label.image = tk_image
    selected_image_path = Path(path)

    result_label.configure(text=f"Ready for inspection | {selected_image_path.name}")
    update_controls()
    return True

def load_pcb_image():
    path = filedialog.askopenfilename(
        parent=root,
        title="Select a PCB image",
        filetypes=[("PCB images", "*.jpg *.jpeg *.png")],
    )

    if path:
        show_pcb_image(path)

def select_test_pcb():
    project_dir = Path(__file__).resolve().parent
    csv_path = project_dir / "data" / "processed" / "pcb2_split.csv"

    try:
        with csv_path.open(encoding="utf-8", newline="") as file:
            test_paths = [
                project_dir / row["path"]
                for row in csv.DictReader(file)
                if row["split"] == "test"
            ]
    except OSError as error:
        messagebox.showerror("Test set unavailable", str(error), parent=root)
        return

    if not test_paths:
        messagebox.showinfo("Test set", "No test PCBs found.", parent=root)
        return

    test_paths.sort(key=lambda path: path.name.casefold())

    picker = tk.Toplevel(root)
    picker.title("Select Test PCB")
    picker.geometry("400x450")
    picker.transient(root)
    picker.grab_set()

    panel = ttk.Frame(picker, padding=12)
    panel.pack(fill="both", expand=True)

    ttk.Label(panel, text=f"Test PCBs: {len(test_paths)}").pack(anchor="w")

    list_frame = ttk.Frame(panel)
    list_frame.pack(fill="both", expand=True, pady=8)

    pcb_list = tk.Listbox(list_frame, exportselection=False)
    scroll = ttk.Scrollbar(list_frame, orient="vertical", command=pcb_list.yview)
    pcb_list.configure(yscrollcommand=scroll.set)

    scroll.pack(side="right", fill="y")
    pcb_list.pack(side="left", fill="both", expand=True)

    for path in test_paths:
        pcb_list.insert("end", path.name)

    def load_selected():
        selection = pcb_list.curselection()
        if selection and show_pcb_image(test_paths[selection[0]]):
            picker.destroy()

    ttk.Button(panel, text="Load Selected PCB", command=load_selected).pack(anchor="e")
    pcb_list.bind("<Double-Button-1>", lambda event: load_selected())
    pcb_list.bind("<Return>", lambda event: load_selected())
    picker.bind("<Escape>", lambda event: picker.destroy())

    pcb_list.selection_set(0)
    pcb_list.focus_set()

# Overview
overview_panel = ttk.Frame(overview_tab, padding=20)
overview_panel.pack(anchor="nw")

overview_status = ttk.Label(
    overview_panel,
    text="Line stopped",
    font=("Segoe UI", 18, "bold"),
)
overview_status.pack(anchor="w", pady=(0, 15))

overview_buttons = ttk.Frame(overview_panel)
overview_buttons.pack(anchor="w")

start_button = ttk.Button(
    overview_buttons,
    text="Start Line",
    command=start_line,
)
start_button.pack(side="left", padx=(0, 8))

stop_button = ttk.Button(
    overview_buttons,
    text="Stop Line",
    command=stop_line,
    state="disabled",
)
stop_button.pack(side="left")

#Inspection
model_bar = ttk.Frame(inspection_tab)
model_bar.pack(fill="x", padx=20, pady=(12, 0))

model_button = ttk.Menubutton(model_bar, text=active_model_name)
model_button.pack(side="right")

model_menu = tk.Menu(model_button, tearoff=False)
model_button.configure(menu=model_menu)


def select_model(model_name):
    global model, active_model_name

    if model_name == active_model_name:
        return

    model = load_model(model_name)
    active_model_name = model_name
    model_button.configure(text=model_name)

    if selected_image_path is None:
        result_label.configure(text="Waiting for a PCB image")
    else:
        result_label.configure(text="Model changed. Click Inspect PCB to inspect again.")


for model_name in MODELS:
    model_menu.add_command(
        label=model_name,
        command=lambda name=model_name: select_model(name),
    )

image_label = ttk.Label(inspection_tab, text="Select a PCB image to inspect")
image_label.pack(padx=20, pady=20)

selected_image_path = None

image_buttons = ttk.Frame(inspection_tab)
image_buttons.pack(pady=10)

load_button = ttk.Button(
    image_buttons,
    text="Load PCB Image",
    command=load_pcb_image,
)
load_button.pack(side="left", padx=4)

test_button = ttk.Button(
    image_buttons,
    text="Select Test PCB",
    command=select_test_pcb,
)
test_button.pack(side="left", padx=4)

def run_inspection():
    if not line_running or selected_image_path is None:
        return

    threshold = MODELS[active_model_name]["threshold"]
    score, decision = inspect_pcb(model, selected_image_path, threshold)

    start_sorting(Path(selected_image_path).name, active_model_name, score, decision)

    result_label.configure(
        text=(
            f"{decision}   |   Model: {active_model_name}   |   "
            f"Defect score: {score:.6f}   |   Threshold: {threshold}"
        )
    )


inspect_button = ttk.Button(
    inspection_tab,
    text="Inspect PCB",
    command=run_inspection,
    state="disabled",
)
inspect_button.pack(pady=5)

result_label = ttk.Label(inspection_tab, text="Waiting for a PCB image")
result_label.pack(pady=10)

#Sorting
sorting_status = ttk.Label(sorting_tab, text="Waiting for inspection")
sorting_status.pack(pady=(20, 5))

sorting_details = ttk.Label(sorting_tab, text="")
sorting_details.pack(pady=5)

belt = tk.Canvas(
    sorting_tab,
    width=760,
    height=320,
    bg="#162235",
    highlightthickness=0,
)
belt.pack(padx=20, pady=15)

belt.create_rectangle(45, 100, 710, 160, fill="#475569", outline="")
belt.create_rectangle(350, 160, 410, 240, fill="#475569", outline="")

belt.create_text(75, 75, text="ENTRY", fill="white")
belt.create_text(380, 75, text="SORTING GATE", fill="white")
belt.create_text(670, 75, text="PASS EXIT", fill="white")

belt.create_rectangle(335, 225, 425, 285, outline="#F87171", width=3)
belt.create_text(380, 302, text="REJECT BIN", fill="white")

gate = belt.create_line(350, 160, 410, 160, fill="#94A3B8", width=5)
pcb = belt.create_rectangle(0, 0, 0, 0, fill="#38BDF8", outline="white", state="hidden")

sorting_job = None

passed_count = 0
rejected_count = 0

stats_summary = ttk.Label(
    statistics_tab,
    text="Completed: 0    |    Passed: 0    |    Rejected: 0",
    font=("Segoe UI", 15),
)
stats_summary.pack(anchor="w", padx=20, pady=20)

columns = ("number", "filename", "model", "score", "decision")

history_table = ttk.Treeview(
    statistics_tab,
    columns=columns,
    show="headings",
    height=12,
)

for column, heading, width in (
    ("number", "#", 50),
    ("filename", "PCB file", 160),
    ("model", "Model", 180),
    ("score", "Defect score", 120),
    ("decision", "Decision", 100),
):
    history_table.heading(column, text=heading)
    history_table.column(column, width=width, anchor="center")

history_table.pack(fill="both", expand=True, padx=20, pady=(0, 20))

def record_sorting_result(filename, model_name, score, decision):
    global passed_count, rejected_count

    if decision == "PASS":
        passed_count += 1
    elif decision == "REJECT":
        rejected_count += 1
    else:
        raise ValueError(f"Unknown sorting decision: {decision}")

    completed = passed_count + rejected_count

    stats_summary.configure(
        text=f"Completed: {completed}    |    Passed: {passed_count}    |    Rejected: {rejected_count}"
    )

    history_table.insert(
        "",
        0,
        values=(completed, filename, model_name, f"{score:.6f}", decision),
    )

def start_sorting(filename, model_name, score, decision):
    global sorting_job

    # Yeni bir inceleme başlatılırsa önceki animasyonun zamanlayıcısını kapat.
    if sorting_job is not None:
        root.after_cancel(sorting_job)
        sorting_job = None

    x, y = 75, 130
    set_plc_signal("sensor", True)
    set_plc_signal("motor", True)
    set_plc_signal("actuator", False)

    belt.coords(pcb, x - 22, y - 15, x + 22, y + 15)
    belt.itemconfigure(pcb, state="normal")
    belt.itemconfigure(gate, fill="#94A3B8")

    sorting_details.configure(
        text=f"{filename}   |   {model_name}   |   Score: {score:.6f}   |   {decision}"
    )
    sorting_status.configure(text="Conveyor running")
    notebook.select(sorting_tab)

    def advance():
        nonlocal x, y
        global sorting_job

        if x < 380:
            x = min(x + 6, 380)

            if x >= 120:
                set_plc_signal("sensor", False)

        elif decision == "REJECT" and y < 255:
            set_plc_signal("motor", False)
            set_plc_signal("actuator", True)
            sorting_status.configure(text="Reject actuator active")
            belt.itemconfigure(gate, fill="#F87171")
            y = min(y + 6, 255)

        elif decision == "PASS" and x < 670:
            x = min(x + 6, 670)

        else:
            sorting_job = None
            set_plc_signal("sensor", False)
            set_plc_signal("motor", False)
            set_plc_signal("actuator", False)
            belt.itemconfigure(gate, fill="#94A3B8")
            destination = "Reject bin" if decision == "REJECT" else "Pass exit"
            sorting_status.configure(text=f"Sorting complete | Destination: {destination}")
            record_sorting_result(filename, model_name, score, decision)
            return

        belt.coords(pcb, x - 22, y - 15, x + 22, y + 15)
        sorting_job = root.after(30, advance)

    advance()

#PLC
plc_panel = ttk.Frame(plc_tab, padding=20)
plc_panel.pack(anchor="nw")

plc_lights = {}

for row, (signal, address, description) in enumerate((
    ("sensor", "I0.0", "PCB entry sensor"),
    ("motor", "Q0.0", "Conveyor motor"),
    ("actuator", "Q0.1", "Reject actuator"),
)):
    ttk.Label(plc_panel, text=address).grid(
        row=row, column=0, padx=(0, 20), pady=8, sticky="w"
    )
    ttk.Label(plc_panel, text=description).grid(
        row=row, column=1, padx=(0, 24), sticky="w"
    )

    light = tk.Label(
        plc_panel,
        text="OFF",
        width=6,
        bg="#475569",
        fg="white",
    )
    light.grid(row=row, column=2)
    plc_lights[signal] = light

root.mainloop()