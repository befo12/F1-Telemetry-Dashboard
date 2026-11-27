# 🏎️ F1 Telemetry & Analysis Dashboard

An interactive data analysis tool for Formula 1 fans and data enthusiasts. This dashboard leverages the **FastF1 API** to fetch real-time and historical race data, providing deep insights into driver performance, telemetry, and race strategies.

## 🚀 Features

* **Race & Qualifying Results:** Detailed leaderboards for every session from 2019 to the current season.
* **Telemetry Analysis:** Compare speed profiles of two drivers on any track to see where they gain/lose time.
* **Pit Stop Strategy:** Analyze tire strategies, pit stop durations, and delta to the leader.
* **Track Intelligence:** Visual circuit maps and location data.
* **Championship Standings:** Interactive charts showing the points progression throughout the season.
* **Event Timeline:** Automatic tracking of Safety Cars, Red Flags, and Penalties.

## 🛠️ Tech Stack

* **Python** (Core Logic)
* **Streamlit** (Web Dashboard Framework)
* **FastF1** (Official F1 Data API Wrapper)
* **Plotly & Matplotlib** (Data Visualization)
* **Pandas** (Data Manipulation)

## 📦 Installation

### Option 1: Docker (recommended)

Requires [Docker](https://docs.docker.com/get-docker/). No local Python setup is needed.

```bash
git clone https://github.com/befo12/F1-Telemetry-Dashboard.git
cd F1-Telemetry-Dashboard
docker compose up --build
```

Then open <http://localhost:8501>. Downloaded F1 data is kept in a Docker volume (`f1_cache`), so sessions you have already opened load much faster next time. Stop the app with `Ctrl+C` or `docker compose down`.

### Option 2: Local Python

1. Clone the repository:
   ```bash
   git clone https://github.com/befo12/F1-Telemetry-Dashboard.git
   cd F1-Telemetry-Dashboard
   ```
2. Install requirements (a virtual environment is recommended):
   ```bash
   pip install -r requirements.txt
   ```
3. Run the app:
   ```bash
   streamlit run app.py
   ```

> **Note:** The first time you open a Grand Prix, FastF1 downloads the session data, which can take a minute. Data is cached in `f1_cache/` afterwards.
