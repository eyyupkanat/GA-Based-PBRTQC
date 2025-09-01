# User Manual – GA-Based PBRTQC

## 1. Introduction
This Python script implements a **Genetic Algorithm (GA)-based optimization approach for Patient-Based Real-Time Quality Control (PBRTQC)**.  
The algorithm optimizes control parameters (window size, EWMA factor, winsorization thresholds, Box-Cox transformation, and decision limits) to minimize false alarms and maximize error detection performance in laboratory patient data.

The workflow consists of:
- Data preprocessing (sorting, winsorization, Box-Cox transformation)  
- EWMA-based monitoring  
- Genetic Algorithm optimization of parameters  
- Evaluation of performance metrics on training and test datasets  
- Export of optimization and simulation results to Excel  

---

## 2. Requirements

### Python version
- **Python 3.8 or later**

### Dependencies
The following Python packages are required:
```bash
pandas
numpy
pyarrow
scipy
deap
multiprocessing (standard library)
```

Install them with:
```bash
pip install pandas numpy pyarrow scipy deap
```

---

## 3. Input Data
The script can now load input files in **Feather, CSV, or Excel** format.  
Supported formats:
- `.feather` → loaded with `pyarrow.feather.read_feather`  
- `.csv` → loaded with `pandas.read_csv`  
- `.xls` / `.xlsx` → loaded with `pandas.read_excel`  

### Required Columns
The dataset must contain the following columns:
- `day`: Day identifier for patient samples  
- `id_day`: Sample order within a day  
- `result_final`: Measured laboratory result  

### Default Input File
```python
DATA_FILE = "Demir58B_v300_new.feather"
```
You may replace this with your dataset (CSV, Excel, or Feather).

---

## 4. How to Run

Run the script from the command line:
```bash
python GA-Based-PBRTQC.py
```

The algorithm will:
1. Load and preprocess the dataset  
2. Split data into training and testing sets  
3. Optimize PBRTQC parameters using GA over **200 generations** with a **population size of 750**  
4. Save optimization and simulation results as Excel files in the working directory  

---

## 5. Output Files

Two sets of Excel files are generated at **checkpoint generations** (50, 100, 150, 200):  

- **Optimization results:**  
  ```
  exp-w{window_size}-g{generation}-p{population_count}-opt.xlsx
  ```
- **Simulation results:**  
  ```
  exp-w{window_size}-g{generation}-p{population_count}-sim.xlsx
  ```

Each file contains:
- Optimized PBRTQC parameters (window size, EWMA alpha, Box-Cox lambda, decision limits)  
- False alarm rate (FAR)  
- Error detection metrics (median NPED, IQR, dropped days, etc.)  

---

## 6. Key Parameters (modifiable inside script)

- `TOTAL_ERROR = 0.10` → Defines systematic error magnitude  
- `GENERATION_COUNT = 200` → Number of GA generations  
- `POPULATION_SIZE = 750` → Number of individuals in GA population  
- `CX_PROB = 0.5` → Crossover probability  
- `MUT_PROB = 0.2` → Mutation probability  
- `CHECKPOINT_GENERATIONS = [50, 100, 150, 200]` → Saves results at these generations  
- `SYSTEMATIC_ERROR_THRESHOLD = 40` → Sample index where systematic error is introduced  

---

## 7. Example Output (console)
The script also prints detailed progress, such as:
```
Generation: 50/200, Population: 750
Checkpoint Generation: 50
Optimization Set Performances:
Best Parameters: {window_size: 20, upper_limit: ..., ewma_alpha: ...}
Train FAR: 1.80 / 1000
Test1 - Score: ...
...
Final Best Parameters:
{window_size: ..., upper_limit: ..., lower_limit: ...}
```

---

## 8. Notes
- The algorithm supports input files in **Feather, CSV, or Excel** formats.  
- False alarms above 2 per 1000 results are penalized heavily.  
- Both **optimization** and **simulation** results are saved for reproducibility.  
- Due to GA randomness, results may differ between runs.  

---

## 9. License
If you wish to share this code openly, consider adding a license file (e.g., MIT, Apache 2.0, or CC-BY-NC depending on your preference).

