from src.evaluation_service import evaluate_motor_file


def main(filepath):
    result = evaluate_motor_file(filepath)

    if result["dropped_rows"]:
        print(f"Filas descartadas por NaN en features: {result['dropped_rows']}")
    print(f"Error medio: {result['error_mean']:.6f}")
    print(f"Fraccion anomala: {result['anomaly_fraction']:.4f}")
    print(f"Umbral fraccion archivo: {result['file_threshold']:.4f}")
    print(f"Ventanas evaluadas: {result['window_count']}")
    print(f"Veredicto: {result['verdict']}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        raise SystemExit("Uso: python evaluate_motor.py data/por_evaluar/carga_100/archivo.xlsx")
    main(sys.argv[1])
