from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from src.evaluation_service import evaluate_motor_file, load_runtime_artifacts


class MotorEvaluatorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("SEMAT - Evaluador de Motores")
        self.root.geometry("720x520")
        self.root.minsize(680, 480)

        self.runtime = None
        self.file_path_var = tk.StringVar()
        self.use_manual_load_var = tk.BooleanVar(value=False)
        self.manual_load_var = tk.StringVar(value="0.75")
        self.status_var = tk.StringVar(value="Interfaz lista. Seleccione un archivo Excel para evaluar.")

        self._build_ui()

    def _build_ui(self):
        container = ttk.Frame(self.root, padding=16)
        container.pack(fill="both", expand=True)
        container.columnconfigure(1, weight=1)

        title = ttk.Label(
            container,
            text="Evaluacion de estado del motor",
            font=("Segoe UI", 16, "bold"),
        )
        title.grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 16))

        ttk.Label(container, text="Archivo Excel").grid(row=1, column=0, sticky="w")
        ttk.Entry(container, textvariable=self.file_path_var).grid(
            row=1, column=1, sticky="ew", padx=(8, 8)
        )
        ttk.Button(container, text="Buscar...", command=self.select_file).grid(
            row=1, column=2, sticky="ew"
        )

        ttk.Checkbutton(
            container,
            text="Ingresar carga manualmente",
            variable=self.use_manual_load_var,
            command=self.toggle_manual_load,
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(12, 0))

        ttk.Label(container, text="Carga manual").grid(row=3, column=0, sticky="w", pady=(8, 0))
        self.manual_load_combo = ttk.Combobox(
            container,
            textvariable=self.manual_load_var,
            values=["0.33", "0.50", "0.75", "1.00"],
            state="disabled",
        )
        self.manual_load_combo.grid(row=3, column=1, sticky="w", padx=(8, 8), pady=(8, 0))

        ttk.Button(container, text="Evaluar archivo", command=self.run_evaluation).grid(
            row=4, column=0, columnspan=3, sticky="ew", pady=(16, 16)
        )

        status = ttk.Label(container, textvariable=self.status_var, foreground="#1f3b5b")
        status.grid(row=5, column=0, columnspan=3, sticky="w", pady=(0, 10))

        columns = ("campo", "valor")
        self.result_table = ttk.Treeview(container, columns=columns, show="headings", height=10)
        self.result_table.heading("campo", text="Campo")
        self.result_table.heading("valor", text="Valor")
        self.result_table.column("campo", width=220, anchor="w")
        self.result_table.column("valor", width=420, anchor="w")
        self.result_table.grid(row=6, column=0, columnspan=3, sticky="nsew")

        scrollbar = ttk.Scrollbar(container, orient="vertical", command=self.result_table.yview)
        self.result_table.configure(yscrollcommand=scrollbar.set)
        scrollbar.grid(row=6, column=3, sticky="ns")

        container.rowconfigure(6, weight=1)

    def toggle_manual_load(self):
        state = "readonly" if self.use_manual_load_var.get() else "disabled"
        self.manual_load_combo.configure(state=state)

    def select_file(self):
        file_path = filedialog.askopenfilename(
            title="Seleccione el archivo Excel",
            filetypes=[("Excel", "*.xlsx")],
        )
        if file_path:
            self.file_path_var.set(file_path)
            self.status_var.set("Archivo seleccionado. Listo para evaluar.")

    def run_evaluation(self):
        file_path = self.file_path_var.get().strip()
        if not file_path:
            messagebox.showwarning("Archivo faltante", "Seleccione un archivo Excel.")
            return

        file_obj = Path(file_path)
        if not file_obj.exists():
            messagebox.showerror("Archivo no encontrado", "La ruta seleccionada no existe.")
            return

        manual_load = None
        if self.use_manual_load_var.get():
            try:
                manual_load = float(self.manual_load_var.get())
            except ValueError:
                messagebox.showerror("Carga invalida", "Ingrese una carga numerica valida.")
                return

        self.status_var.set("Evaluando archivo...")
        self.root.update_idletasks()

        try:
            if self.runtime is None:
                self.status_var.set("Cargando modelo y parametros...")
                self.root.update_idletasks()
                self.runtime = load_runtime_artifacts()

            self.status_var.set("Procesando archivo...")
            self.root.update_idletasks()
            result = evaluate_motor_file(
                file_obj,
                manual_load=manual_load,
                copy_result=True,
                runtime=self.runtime,
            )
        except Exception as exc:
            self.status_var.set("La evaluacion fallo.")
            messagebox.showerror("Error de evaluacion", str(exc))
            return

        self._render_result(result)
        self.status_var.set(f"Evaluacion completada. Veredicto: {result['verdict']}")

    def _render_result(self, result):
        for row in self.result_table.get_children():
            self.result_table.delete(row)

        rows = [
            ("Archivo", result["filename"]),
            ("Veredicto", result["verdict"]),
            ("Carga usada", "-" if result["load_value"] is None else f"{result['load_value']:.2f}"),
            ("Error medio", f"{result['error_mean']:.6f}"),
            ("Fraccion anomalas", f"{result['anomaly_fraction']:.4f}"),
            ("Umbral archivo", f"{result['file_threshold']:.4f}"),
            ("Umbral ventana", f"{result['window_threshold']:.6f}"),
            ("Ventanas evaluadas", str(result["window_count"])),
            ("Ventanas anomalas", str(result["anomalous_windows"])),
            ("Filas descartadas", str(result["dropped_rows"])),
            ("Ventana usada", f"{result['window_size']} / stride {result['window_stride']}"),
            ("Copia guardada en", result["copied_to"] or "-"),
        ]

        for field, value in rows:
            self.result_table.insert("", "end", values=(field, value))


def main():
    print("Interfaz iniciada. Abra la ventana 'SEMAT - Evaluador de Motores'.")
    root = tk.Tk()
    app = MotorEvaluatorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
