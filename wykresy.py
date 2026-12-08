import random
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter


# ============================================================
# CONFIGURATION
# ============================================================

CSV_FILES = [
    "cn5.csv",
    "cn52.csv",
    "cn32.csv",
    "cn18.csv",
    "cn25.csv",
    "cn20.csv",
    # Add your seventh CSV file here if needed.
]

OUTPUT_DIR = Path("wykresy")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LAST_DAYS = 10

TIME_COL = "time [days]"
WATER_COL = "water_t [C]"
WALL_COL = "wall_t [C]"
NEAR_COL = "near_t [C]"
SIM_TIME_COL = "time of simulation"

TEMP_COLUMNS = {
    WATER_COL: "Water temperature",
    WALL_COL: "Wall temperature",
    NEAR_COL: "Near temperature",
}


# ============================================================
# LOAD CSV FILES
# ============================================================

def load_csv(filename):
    """Load and validate one CSV file."""

    path = Path(filename)

    if not path.exists():
        print(f"File not found: {filename}")
        return None

    try:
        df = pd.read_csv(path)
        df.columns = df.columns.str.strip()

        required_columns = [
            TIME_COL,
            WATER_COL,
            WALL_COL,
            NEAR_COL,
        ]

        missing = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing:
            print(f"Missing columns in {filename}: {missing}")
            print(f"Available columns: {df.columns.tolist()}")
            return None

        numeric_columns = [
            "iteration",
            "dt [s]",
            TIME_COL,
            WATER_COL,
            WALL_COL,
            NEAR_COL,
            "far_t [C]",
            SIM_TIME_COL,
        ]

        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(
                    df[col],
                    errors="coerce"
                )

        df = df.dropna(subset=[TIME_COL])
        df = df.sort_values(TIME_COL)
        df = df.reset_index(drop=True)

        if df.empty:
            print(f"No valid simulation data in {filename}")
            return None

        print(f"Loaded: {filename}")
        print(f"  Number of rows: {len(df)}")
        print(
            f"  Simulation time: "
            f"{df[TIME_COL].min():.4f}–"
            f"{df[TIME_COL].max():.4f} days"
        )

        return df

    except Exception as error:
        print(f"Error reading {filename}: {error}")
        return None


data = {}

for filename in CSV_FILES:
    df = load_csv(filename)

    if df is not None:
        data[filename] = df

if not data:
    raise RuntimeError(
        "No CSV files could be loaded. "
        "Check the file names, working directory and CSV headers."
    )


# ============================================================
# SELECT LAST 10 AVAILABLE DAYS
# ============================================================

def get_last_days(df):
    """Return the last 10 available simulation days."""

    max_day = df[TIME_COL].max()
    min_day = max(
        df[TIME_COL].min(),
        max_day - LAST_DAYS
    )

    return df[
        (df[TIME_COL] >= min_day) &
        (df[TIME_COL] <= max_day)
    ].copy()


# ============================================================
# TEMPERATURE PLOTS
# ============================================================

def plot_temperature(column, title, output_filename):
    """Plot one temperature variable for all CSV files."""

    fig, ax = plt.subplots(figsize=(12, 7))
    plotted = 0

    for filename, df in data.items():
        period = get_last_days(df)
        period = period.dropna(subset=[column])

        if period.empty:
            print(
                f"No valid {column} data in {filename}"
            )
            continue

        ax.plot(
            period[TIME_COL],
            period[column],
            label=filename,
            linewidth=1.8
        )

        print(
            f"{filename}: {title}, "
            f"days {period[TIME_COL].min():.3f}–"
            f"{period[TIME_COL].max():.3f}"
        )

        plotted += 1

    if plotted == 0:
        plt.close(fig)
        print(f"No data available for {title}")
        return



    ax.set_xlabel("Simulation time [days]", fontsize=11)
    ax.set_ylabel("Temperature [°C]", fontsize=11)

    ax.grid(
        True,
        linestyle="--",
        alpha=0.3
    )

    ax.yaxis.set_major_formatter(
        FormatStrFormatter("%.4f")
    )

    # Place the Near Temperature legend outside the plot.
    if column == NEAR_COL:
        ax.legend(
            title="CSV file",
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            frameon=False,
            fontsize=9,
            title_fontsize=10
        )

        fig.tight_layout(
            rect=[0, 0, 0.80, 1]
        )
    else:
        ax.legend(
            title="CSV file",
            loc="best",
            frameon=False
        )

        fig.tight_layout()

    output_path = OUTPUT_DIR / output_filename

    fig.savefig(
        output_path,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)
    print(f"Saved: {output_path}")


# 1. Water temperature
plot_temperature(
    WATER_COL,
    "Water Temperature",
    "01_water_temperature.png"
)

# 2. Wall temperature
plot_temperature(
    WALL_COL,
    "Wall Temperature",
    "02_wall_temperature.png"
)

# 3. Near temperature
plot_temperature(
    NEAR_COL,
    "Near Temperature",
    "03_near_temperature.png"
)


# ============================================================
# EXECUTION TIME: SLOWEST TO FASTEST
# ============================================================

def plot_execution_time():
    """Plot execution time as horizontal bars, slowest first."""

    execution_times = {}

    for filename, df in data.items():

        if SIM_TIME_COL not in df.columns:
            print(
                f"Missing '{SIM_TIME_COL}' in {filename}"
            )
            continue

        values = df[SIM_TIME_COL].dropna()

        if values.empty:
            print(
                f"No execution-time values in {filename}"
            )
            continue

        # Assumes the last value is the total runtime in seconds.
        total_time = float(values.iloc[-1])

        execution_times[filename] = total_time

    if not execution_times:
        print("No execution-time data available.")
        return

    # Sort from slowest to fastest.
    sorted_times = sorted(
        execution_times.items(),
        key=lambda item: item[1],
        reverse=True
    )

    labels = [item[0] for item in sorted_times]
    times = [item[1] for item in sorted_times]

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.barh(
        labels,
        times,
        height=0.62,
        edgecolor="black",
        linewidth=0.5
    )

    # Slowest simulation at the top.
    ax.invert_yaxis()

    max_time = max(times)

    # Leave space for the labels at the ends of the bars.
    ax.set_xlim(
        0,
        max_time * 1.20 if max_time > 0 else 1
    )

    for bar, runtime in zip(bars, times):
        ax.text(
            bar.get_width() + max_time * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{runtime:.3f} s",
            va="center",
            ha="left",
            fontsize=10
        )

    ax.set_title(
        "Simulation Execution Time",
        fontsize=15,
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel("Execution time [s]", fontsize=11)
    ax.set_ylabel("CSV file", fontsize=11)

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    output_path = OUTPUT_DIR / "04_execution_time.png"

    fig.savefig(
        output_path,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nExecution times, slowest to fastest:")

    for filename, runtime in sorted_times:
        print(f"  {filename}: {runtime:.3f} s")

    print(f"Saved: {output_path}")


plot_execution_time()


# ============================================================
# TEMPERATURES DURING THE FIRST SIMULATION DAY
# RANDOM CSV FILE
# ============================================================

def plot_first_day():
    """Plot water, wall and near temperatures during day one."""

    filename = random.choice(list(data.keys()))
    df = data[filename]

    # Assumes simulation time starts at day 0.
    first_day = df[
        (df[TIME_COL] >= 0) &
        (df[TIME_COL] <= 1)
    ].copy()

    if first_day.empty:
        print(
            f"No data for days 0–1 in {filename}. "
            "Check the simulation time range."
        )
        return

    fig, ax = plt.subplots(figsize=(12, 7))

    ax.plot(
        first_day[TIME_COL],
        first_day[WATER_COL],
        label="Water temperature",
        linewidth=1.8
    )

    ax.plot(
        first_day[TIME_COL],
        first_day[WALL_COL],
        label="Wall temperature",
        linewidth=1.8
    )

    ax.plot(
        first_day[TIME_COL],
        first_day[NEAR_COL],
        label="Near temperature",
        linewidth=1.8
    )

    ax.set_title(
        f"Temperatures During the First Simulation Day ({filename})",
        fontsize=14,
        fontweight="bold",
        pad=14
    )

    ax.set_xlabel("Simulation time [days]", fontsize=11)
    ax.set_ylabel("Temperature [°C]", fontsize=11)

    ax.grid(
        True,
        linestyle="--",
        alpha=0.3
    )

    ax.legend(
        title="Temperature",
        frameon=False
    )

    ax.yaxis.set_major_formatter(
        FormatStrFormatter("%.4f")
    )

    fig.tight_layout()

    output_path = OUTPUT_DIR / "05_first_day_temperatures.png"

    fig.savefig(
        output_path,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"\nRandomly selected file for first-day plot: "
        f"{filename}"
    )
    print(f"Saved: {output_path}")


plot_first_day()


# ============================================================
# FINISHED
# ============================================================

print("\nAll plots have been generated.")
print(f"Output directory: {OUTPUT_DIR.resolve()}")