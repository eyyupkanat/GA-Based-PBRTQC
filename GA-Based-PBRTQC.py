import pandas as pd
import numpy as np
from pyarrow.feather import read_feather
from scipy.stats import boxcox, boxcox_normmax
from deap import base, creator, tools
import multiprocessing
import pyarrow.feather as feather


TEST_NAME = "exp"
TOTAL_ERROR = 0.10
CHECKPOINT_GENERATIONS = [50, 100, 150, 200]
GENERATION_COUNT = 200
POPULATION_SIZE = 750
CX_PROB = 0.5
MUT_PROB = 0.2
SYSTEMATIC_ERROR_THRESHOLD = 40




def inv_boxcox(y, lmbda):
    if lmbda == 0:
        return np.exp(y)
    else:
        return np.power(lmbda * y + 1, 1 / lmbda)

def generate_error_multipliers(total_error):
    """
    Verilen total_error değerine göre 6 test senaryosu için hata multiplikatörleri üretir.
    Pozitif senaryolar: total_error'un yarısı, tamamı, iki katı kadar pozitif.
    Negatif senaryolar: total_error'un yarısı, tamamı, iki katı kadar negatif.
    """
    factors = [0.5, 1.0, 2.0, -0.5, -1.0, -2.0]
    return [1 + factor * total_error for factor in factors]



def preprocess_data(data):
    return data.sort_values(by=['day', 'id_day'])

def apply_winsorization(data, lower, upper):
    data['result_final'] = np.clip(data['result_final'], lower, upper)
    return data

def apply_boxcox(data, lambda_value=None):
    """
    Verinin pozitif olması için kaydırma yapıldıktan sonra,
    eğer lambda_value verilmişse onu kullanır; aksi halde MLE yöntemiyle optimal lambda değeri bulunur.
    """
    shifted_data = data['result_final'] - data['result_final'].min() + 1
    if lambda_value is None:
        lambda_value = boxcox_normmax(shifted_data, method='mle')
    try:
        transformed_data = boxcox(shifted_data, lmbda=lambda_value)
        data['result_final'] = transformed_data
    except ValueError as e:
        print(f"Box-Cox dönüşümü sırasında hata: {e}")
        raise
    return data, lambda_value

def calculate_ewma(data, window_size, ewma_alpha):
    return data.groupby('day')['result_final'].transform(
        lambda x: x.ewm(alpha=ewma_alpha, adjust=False, min_periods=window_size).mean()
    )


def repair_individual(ind):
    epsilon = 0.01

    ind[0] = int(round(ind[0]))
    if ind[0] < 6:
        ind[0] = 6
    elif ind[0] > 70:
        ind[0] = 70


    if ind[2] >= ind[1]:
        ind[2] = ind[1] - epsilon


    if ind[3] >= ind[4]:
        ind[3] = ind[4] - epsilon


    if ind[5] <= 0:
        ind[5] = 0.01
    elif ind[5] > 1:
        ind[5] = 1.0
    return ind


def repair_operator(func):
    def wrapper(*args, **kwargs):
        offspring = func(*args, **kwargs)
        for ind in offspring:
            repair_individual(ind)
        return offspring
    return wrapper


def load_data(file_path):
    """
    Loads dataset from Feather, CSV, or Excel file.
    The file must include columns: ['day', 'id_day', 'result_final'].
    """
    ext = os.path.splitext(file_path)[-1].lower()

    if ext == ".feather":
        data = read_feather(file_path)
    elif ext == ".csv":
        data = pd.read_csv(file_path)
    elif ext in [".xls", ".xlsx"]:
        data = pd.read_excel(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Please provide a .feather, .csv, or .xlsx file.")

    return data


# ----------------------------
# MAIN DATA FILE
# ----------------------------
DATA_FILE = "exp.xlsx"  # Change to your dataset path
data = load_data(DATA_FILE)


total_records = len(data)
half_records = total_records / 2
daily_counts = data.groupby('day').size().reset_index(name='count')
daily_counts['cumulative'] = daily_counts['count'].cumsum()
split_day = daily_counts[daily_counts['cumulative'] <= half_records]['day'].max()
if pd.isna(split_day):
    split_day = daily_counts['day'].iloc[0]
first_part = data[data['day'] <= split_day]
second_part = data[data['day'] > split_day]
data = first_part.copy()


train_set = data.copy()


TRAIN_DAY_COUNT = train_set['day'].nunique()
TEST_DAY_COUNT = second_part['day'].nunique()


baseline_winsor_lower = train_set['result_final'].quantile(0.05)
baseline_winsor_upper = train_set['result_final'].quantile(0.95)
train_baseline = apply_winsorization(train_set.copy(), baseline_winsor_lower, baseline_winsor_upper)
train_baseline, baseline_lambda = apply_boxcox(train_baseline, lambda_value=None)
print("Determined baseline Box-Cox lambda:", baseline_lambda)
mean_val = train_baseline['result_final'].mean()
sd_val = train_baseline['result_final'].std()
print("Box-Cox transformed train_set mean:", mean_val)
print("Box-Cox transformed train_set std:", sd_val)



def evaluate_performance(individual):
    try:

        window_size, upper_limit, lower_limit, winsor_lower, winsor_upper, ewma_alpha = individual


        train_processed = apply_winsorization(train_set.copy(), winsor_lower, winsor_upper)
        train_processed, lambda_value = apply_boxcox(train_processed, lambda_value=None)

        train_processed['EWMA'] = calculate_ewma(train_processed, int(window_size), ewma_alpha)
        train_processed['Alarm'] = ((train_processed['EWMA'] > upper_limit) |
                                    (train_processed['EWMA'] < lower_limit)).astype(int)


        false_alarms = train_processed['Alarm'].sum()
        far_value = (false_alarms / len(train_processed)) * 1000
        if far_value > 2:
            return (1e6,)


        train_alarm_flag = {}
        far_day_dict = {}
        for day, group in train_processed.groupby('day'):
            alarms_in_day = group[group['Alarm'] == 1]
            if not alarms_in_day.empty:
                far_alarm_order = alarms_in_day['id_day'].iloc[0]
                train_alarm_flag[day] = True
            else:
                far_alarm_order = group['id_day'].iloc[-1]
                train_alarm_flag[day] = False
            far_day_dict[day] = far_alarm_order


        def compute_test_performance(test_data, error_multiplier, subtract_offset, score_multiplier=1.0):
            test_data = test_data.copy()
            # Sistematik hata eklemesi: belirli eşikten (SYSTEMATIC_ERROR_THRESHOLD) sonraki hastalar çarpan etkisiyle güncelleniyor.
            test_data.loc[test_data['id_day'] > SYSTEMATIC_ERROR_THRESHOLD, 'result_final'] *= error_multiplier
            test_processed = apply_winsorization(test_data.copy(), winsor_lower, winsor_upper)
            test_processed, _ = apply_boxcox(test_processed, lambda_value=lambda_value)
            test_processed['EWMA'] = calculate_ewma(test_processed, int(window_size), ewma_alpha)
            test_processed['Alarm'] = ((test_processed['EWMA'] > upper_limit) |
                                       (test_processed['EWMA'] < lower_limit)).astype(int)
            npeds = []
            dropped_days = 0
            non_alarm_day_count = 0
            non_alarm_npeds = []
            for day, group in test_processed.groupby('day'):
                alarms_in_day = group[group['Alarm'] == 1]
                if alarms_in_day.empty:
                    non_alarm_day_count += 1
                    current_nped = group['id_day'].iloc[-1]
                    non_alarm_npeds.append(current_nped - subtract_offset)
                    nped = current_nped
                else:
                    nped = alarms_in_day['id_day'].iloc[0]
                if train_alarm_flag.get(day, False):
                    if far_day_dict.get(day, nped) <= nped:
                        dropped_days += 1
                        continue
                npeds.append(nped - subtract_offset)
            if len(npeds) == 0:
                return 1e6, {'dropped_days': dropped_days,
                             'non_alarm_day_count': non_alarm_day_count,
                             'non_alarm_npeds': non_alarm_npeds}
            mnped = np.median(npeds)
            iqr = np.percentile(npeds, 75) - np.percentile(npeds, 25)
            score = (2.8 * mnped + 1 * iqr + int(window_size)) * score_multiplier
            return score, {'mnped': mnped, 'iqr': iqr, 'npeds': npeds, 'nped_count': len(npeds),
                           'dropped_days': dropped_days,
                           'non_alarm_day_count': non_alarm_day_count,
                           'non_alarm_npeds': non_alarm_npeds}


        error_multipliers = generate_error_multipliers(TOTAL_ERROR)
        score1, stats1 = compute_test_performance(train_set, error_multipliers[0], SYSTEMATIC_ERROR_THRESHOLD, score_multiplier=1.0)
        score2, stats2 = compute_test_performance(train_set, error_multipliers[1], SYSTEMATIC_ERROR_THRESHOLD, score_multiplier=1.0)
        score3, stats3 = compute_test_performance(train_set, error_multipliers[2], SYSTEMATIC_ERROR_THRESHOLD, score_multiplier=1.0)
        score4, stats4 = compute_test_performance(train_set, error_multipliers[3], SYSTEMATIC_ERROR_THRESHOLD, score_multiplier=1.0)
        score5, stats5 = compute_test_performance(train_set, error_multipliers[4], SYSTEMATIC_ERROR_THRESHOLD, score_multiplier=1.0)
        score6, stats6 = compute_test_performance(train_set, error_multipliers[5], SYSTEMATIC_ERROR_THRESHOLD, score_multiplier=1.0)

        total_score = score1 + score2 + score3 + score4 + score5 + score6
        return (total_score,)
    except Exception as e:
        print(f"Hata: {e} | Birey: {individual}")
        return (1e6,)



creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
creator.create("Individual", list, fitness=creator.FitnessMin)

toolbox = base.Toolbox()
toolbox.register("attr_window_size", np.random.randint, 8, 40)
toolbox.register("attr_upper_limit", np.random.uniform, mean_val, mean_val + 2 * sd_val)
toolbox.register("attr_lower_limit", np.random.uniform, mean_val - 2 * sd_val, mean_val)
toolbox.register("attr_winsor_lower", np.random.uniform,
                 train_set['result_final'].quantile(0.01), train_set['result_final'].quantile(0.10))
toolbox.register("attr_winsor_upper", np.random.uniform,
                 train_set['result_final'].quantile(0.90), train_set['result_final'].quantile(0.99))
toolbox.register("attr_ewma_alpha", np.random.uniform, 0.01, 1)

toolbox.register("individual", tools.initCycle, creator.Individual,
                 (toolbox.attr_window_size, toolbox.attr_upper_limit, toolbox.attr_lower_limit,
                  toolbox.attr_winsor_lower, toolbox.attr_winsor_upper, toolbox.attr_ewma_alpha))
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

toolbox.register("evaluate", evaluate_performance)
toolbox.register("mate", tools.cxBlend, alpha=0.5)
toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=1, indpb=0.2)
toolbox.register("select", tools.selTournament, tournsize=3)

toolbox.decorate("mate", repair_operator)
toolbox.decorate("mutate", repair_operator)


def checkpoint_evaluation(generation, best_solution, pop_count):

    window_size = int(round(best_solution[0]))
    upper_limit = best_solution[1]
    lower_limit = best_solution[2]
    winsor_lower = best_solution[3]
    winsor_upper = best_solution[4]
    ewma_alpha = best_solution[5]


    train_day_count = train_set['day'].nunique()
    test_day_count = second_part['day'].nunique()


    temp_data = apply_winsorization(train_set.copy(), winsor_lower, winsor_upper)
    shift_val = temp_data['result_final'].min()

    train_processed, best_lambda = apply_boxcox(temp_data, lambda_value=None)

    train_processed['EWMA'] = calculate_ewma(train_processed, window_size, ewma_alpha)
    train_processed['Alarm'] = ((train_processed['EWMA'] > upper_limit) | (train_processed['EWMA'] < lower_limit)).astype(int)
    false_alarms = train_processed['Alarm'].sum()
    far_value = (false_alarms / len(train_processed)) * 1000


    real_control_upper = inv_boxcox(upper_limit, best_lambda) + shift_val - 1
    real_control_lower = inv_boxcox(lower_limit, best_lambda) + shift_val - 1

    train_alarm_flag = {}
    far_day_dict = {}
    for day, group in train_processed.groupby('day'):
        alarms_in_day = group[group['Alarm'] == 1]
        if not alarms_in_day.empty:
            far_alarm_order = alarms_in_day['id_day'].iloc[0]
            train_alarm_flag[day] = True
        else:
            far_alarm_order = group['id_day'].iloc[-1]
            train_alarm_flag[day] = False
        far_day_dict[day] = far_alarm_order

    def compute_test_performance_final_local(test_data, error_multiplier, subtract_offset, score_multiplier=1.0):
        test_data = test_data.copy()
        test_data.loc[test_data['id_day'] > SYSTEMATIC_ERROR_THRESHOLD, 'result_final'] *= error_multiplier
        test_processed = apply_winsorization(test_data.copy(), winsor_lower, winsor_upper)
        test_processed, _ = apply_boxcox(test_processed, lambda_value=best_lambda)
        test_processed['EWMA'] = calculate_ewma(test_processed, window_size, ewma_alpha)
        test_processed['Alarm'] = ((test_processed['EWMA'] > upper_limit) | (test_processed['EWMA'] < lower_limit)).astype(int)
        npeds = []
        dropped_days = 0
        non_alarm_day_count = 0
        non_alarm_npeds = []
        for day, group in test_processed.groupby('day'):
            alarms_in_day = group[group['Alarm'] == 1]
            if alarms_in_day.empty:
                non_alarm_day_count += 1
                current_nped = group['id_day'].iloc[-1]
                non_alarm_npeds.append(current_nped - subtract_offset)
                nped = current_nped
            else:
                nped = alarms_in_day['id_day'].iloc[0]
            if train_alarm_flag.get(day, False):
                if far_day_dict.get(day, nped) <= nped:
                    dropped_days += 1
                    continue
            npeds.append(nped - subtract_offset)
        if len(npeds) == 0:
            return 1e6, {'dropped_days': dropped_days,
                         'non_alarm_day_count': non_alarm_day_count,
                         'non_alarm_npeds': non_alarm_npeds}
        mnped = np.median(npeds)
        iqr = np.percentile(npeds, 75) - np.percentile(npeds, 25)
        score = (2.8 * mnped + 1 * iqr + int(window_size)) * score_multiplier
        return score, {'mnped': mnped, 'iqr': iqr, 'npeds': npeds, 'nped_count': len(npeds),
                       'dropped_days': dropped_days,
                       'non_alarm_day_count': non_alarm_day_count,
                       'non_alarm_npeds': non_alarm_npeds}

    error_multipliers = generate_error_multipliers(TOTAL_ERROR)
    test1_score, test1_stats = compute_test_performance_final_local(train_set, error_multipliers[0], SYSTEMATIC_ERROR_THRESHOLD, score_multiplier=1.0)
    test2_score, test2_stats = compute_test_performance_final_local(train_set, error_multipliers[1], SYSTEMATIC_ERROR_THRESHOLD, score_multiplier=1.0)
    test3_score, test3_stats = compute_test_performance_final_local(train_set, error_multipliers[2], SYSTEMATIC_ERROR_THRESHOLD, score_multiplier=1.0)
    test4_score, test4_stats = compute_test_performance_final_local(train_set, error_multipliers[3], SYSTEMATIC_ERROR_THRESHOLD, score_multiplier=1.0)
    test5_score, test5_stats = compute_test_performance_final_local(train_set, error_multipliers[4], SYSTEMATIC_ERROR_THRESHOLD, score_multiplier=1.0)
    test6_score, test6_stats = compute_test_performance_final_local(train_set, error_multipliers[5], SYSTEMATIC_ERROR_THRESHOLD, score_multiplier=1.0)
    total_test_score = test1_score + test2_score + test3_score + test4_score + test5_score + test6_score

    results = {
        "test_name": [TEST_NAME],
        "type": ["opt"],  # Optimizasyon çıktısı için
        "window_size": [window_size],
        "upper_limit": [upper_limit],
        "lower_limit": [lower_limit],
        "winsor_lower": [winsor_lower],
        "winsor_upper": [winsor_upper],
        "ewma_alpha": [ewma_alpha],
        "systematic_threshold": [SYSTEMATIC_ERROR_THRESHOLD],
        "train_FAR": [far_value],
        "best_lambda": [best_lambda],
        "real_konrol_upper": [real_control_upper],
        "real_konrol_lower": [real_control_lower],
        "train_day_count": [train_day_count],
        "test_day_count": [test_day_count],
        "test1_score": [test1_score],
        "test1_mnped": [test1_stats['mnped'] if test1_stats is not None else None],
        "test1_iqr": [test1_stats['iqr'] if test1_stats is not None else None],
        "test1_npeds": [str(test1_stats['npeds']) if test1_stats is not None else None],
        "test1_dropped_days": [test1_stats['dropped_days'] if test1_stats is not None else None],
        "test1_non_alarm_day_count": [test1_stats['non_alarm_day_count'] if test1_stats is not None else None],
        "test1_non_alarm_npeds": [str(test1_stats['non_alarm_npeds']) if test1_stats is not None else None],
        "test2_score": [test2_score],
        "test2_mnped": [test2_stats['mnped'] if test2_stats is not None else None],
        "test2_iqr": [test2_stats['iqr'] if test2_stats is not None else None],
        "test2_npeds": [str(test2_stats['npeds']) if test2_stats is not None else None],
        "test2_dropped_days": [test2_stats['dropped_days'] if test2_stats is not None else None],
        "test2_non_alarm_day_count": [test2_stats['non_alarm_day_count'] if test2_stats is not None else None],
        "test2_non_alarm_npeds": [str(test2_stats['non_alarm_npeds']) if test2_stats is not None else None],
        "test3_score": [test3_score],
        "test3_mnped": [test3_stats['mnped'] if test3_stats is not None else None],
        "test3_iqr": [test3_stats['iqr'] if test3_stats is not None else None],
        "test3_npeds": [str(test3_stats['npeds']) if test3_stats is not None else None],
        "test3_dropped_days": [test3_stats['dropped_days'] if test3_stats is not None else None],
        "test3_non_alarm_day_count": [test3_stats['non_alarm_day_count'] if test3_stats is not None else None],
        "test3_non_alarm_npeds": [str(test3_stats['non_alarm_npeds']) if test3_stats is not None else None],
        "test4_score": [test4_score],
        "test4_mnped": [test4_stats['mnped'] if test4_stats is not None else None],
        "test4_iqr": [test4_stats['iqr'] if test4_stats is not None else None],
        "test4_npeds": [str(test4_stats['npeds']) if test4_stats is not None else None],
        "test4_dropped_days": [test4_stats['dropped_days'] if test4_stats is not None else None],
        "test4_non_alarm_day_count": [test4_stats['non_alarm_day_count'] if test4_stats is not None else None],
        "test4_non_alarm_npeds": [str(test4_stats['non_alarm_npeds']) if test4_stats is not None else None],
        "test5_score": [test5_score],
        "test5_mnped": [test5_stats['mnped'] if test5_stats is not None else None],
        "test5_iqr": [test5_stats['iqr'] if test5_stats is not None else None],
        "test5_npeds": [str(test5_stats['npeds']) if test5_stats is not None else None],
        "test5_dropped_days": [test5_stats['dropped_days'] if test5_stats is not None else None],
        "test5_non_alarm_day_count": [test5_stats['non_alarm_day_count'] if test5_stats is not None else None],
        "test5_non_alarm_npeds": [str(test5_stats['non_alarm_npeds']) if test5_stats is not None else None],
        "test6_score": [test6_score],
        "test6_mnped": [test6_stats['mnped'] if test6_stats is not None else None],
        "test6_iqr": [test6_stats['iqr'] if test6_stats is not None else None],
        "test6_npeds": [str(test6_stats['npeds']) if test6_stats is not None else None],
        "test6_dropped_days": [test6_stats['dropped_days'] if test6_stats is not None else None],
        "test6_non_alarm_day_count": [test6_stats['non_alarm_day_count'] if test6_stats is not None else None],
        "test6_non_alarm_npeds": [str(test6_stats['non_alarm_npeds']) if test6_stats is not None else None],
        "total_test_score": [total_test_score],
        "ngen": [generation],
        "population_count": [pop_count]
    }
    results_df = pd.DataFrame(results)
    excel_filename_opt = f"{TEST_NAME}-w{window_size}-g{generation}-p{pop_count}-opt.xlsx"
    results_df.to_excel(excel_filename_opt, index=False)

    print(f"\nCheckpoint Generation: {generation}")
    print("Optimization Set Performansları:")
    print("En İyi Parametreler:", {
        "window_size": window_size,
        "upper_limit": upper_limit,
        "lower_limit": lower_limit,
        "winsor_lower": winsor_lower,
        "winsor_upper": winsor_upper,
        "ewma_alpha": ewma_alpha,
        "best_lambda": best_lambda,
        "real_konrol_upper": real_control_upper,
        "real_konrol_lower": real_control_lower
    })
    print(f"Train FAR: {far_value:.2f} / 1000")
    print("Train Day Count:", train_day_count)
    print("Test Day Count:", test_day_count)
    print("Test Set Performansları:")
    print("Test1 - Score: {:.2f}, Stats: {}".format(test1_score, test1_stats))
    print("Test2 - Score: {:.2f}, Stats: {}".format(test2_score, test2_stats))
    print("Test3 - Score: {:.2f}, Stats: {}".format(test3_score, test3_stats))
    print("Test4 - Score: {:.2f}, Stats: {}".format(test4_score, test4_stats))
    print("Test5 - Score: {:.2f}, Stats: {}".format(test5_score, test5_stats))
    print("Test6 - Score: {:.2f}, Stats: {}".format(test6_score, test6_stats))
    print(f"Toplam Test Score: {total_test_score:.2f}")


    simulation_data = second_part.copy()
    sim_train_set = simulation_data.copy()

    sim_temp = apply_winsorization(sim_train_set.copy(), winsor_lower, winsor_upper)
    sim_shift_val = sim_temp['result_final'].min()

    sim_train_processed = apply_winsorization(sim_train_set.copy(), winsor_lower, winsor_upper)
    sim_train_processed, _ = apply_boxcox(sim_train_processed, lambda_value=best_lambda)
    sim_train_processed['EWMA'] = calculate_ewma(sim_train_processed, window_size, ewma_alpha)
    sim_train_processed['Alarm'] = ((sim_train_processed['EWMA'] > upper_limit) | (sim_train_processed['EWMA'] < lower_limit)).astype(int)
    sim_false_alarms = sim_train_processed['Alarm'].sum()
    sim_far_value = (sim_false_alarms / len(sim_train_processed)) * 1000


    sim_real_control_upper = inv_boxcox(upper_limit, best_lambda) + sim_shift_val - 1
    sim_real_control_lower = inv_boxcox(lower_limit, best_lambda) + sim_shift_val - 1

    sim_train_alarm_flag = {}
    sim_far_day_dict = {}
    for day, group in sim_train_processed.groupby('day'):
        alarms_in_day = group[group['Alarm'] == 1]
        if not alarms_in_day.empty:
            far_alarm_order = alarms_in_day['id_day'].iloc[0]
            sim_train_alarm_flag[day] = True
        else:
            far_alarm_order = group['id_day'].iloc[-1]
            sim_train_alarm_flag[day] = False
        sim_far_day_dict[day] = far_alarm_order

    def compute_sim_test_performance_local(test_data, error_multiplier, subtract_offset, score_multiplier=1.0):
        test_data = test_data.copy()
        test_data.loc[test_data['id_day'] > SYSTEMATIC_ERROR_THRESHOLD, 'result_final'] *= error_multiplier
        test_processed = apply_winsorization(test_data.copy(), winsor_lower, winsor_upper)
        test_processed, _ = apply_boxcox(test_processed, lambda_value=best_lambda)
        test_processed['EWMA'] = calculate_ewma(test_processed, window_size, ewma_alpha)
        test_processed['Alarm'] = ((test_processed['EWMA'] > upper_limit) | (test_processed['EWMA'] < lower_limit)).astype(int)
        npeds = []
        dropped_days = 0
        non_alarm_day_count = 0
        non_alarm_npeds = []
        for day, group in test_processed.groupby('day'):
            alarms_in_day = group[group['Alarm'] == 1]
            if alarms_in_day.empty:
                non_alarm_day_count += 1
                current_nped = group['id_day'].iloc[-1]
                non_alarm_npeds.append(current_nped - subtract_offset)
                nped = current_nped
            else:
                nped = alarms_in_day['id_day'].iloc[0]
            if sim_train_alarm_flag.get(day, False):
                if sim_far_day_dict.get(day, nped) <= nped:
                    dropped_days += 1
                    continue
            npeds.append(nped - subtract_offset)
        if len(npeds) == 0:
            return 1e6, {'dropped_days': dropped_days,
                         'non_alarm_day_count': non_alarm_day_count,
                         'non_alarm_npeds': non_alarm_npeds}
        mnped = np.median(npeds)
        iqr = np.percentile(npeds, 75) - np.percentile(npeds, 25)
        score = (2.8 * mnped + iqr + int(window_size)) * score_multiplier
        return score, {'mnped': mnped, 'iqr': iqr, 'npeds': npeds, 'nped_count': len(npeds),
                       'dropped_days': dropped_days,
                       'non_alarm_day_count': non_alarm_day_count,
                       'non_alarm_npeds': non_alarm_npeds}

    sim_test1_score, sim_test1_stats = compute_sim_test_performance_local(simulation_data, error_multipliers[0], SYSTEMATIC_ERROR_THRESHOLD, score_multiplier=1.0)
    sim_test2_score, sim_test2_stats = compute_sim_test_performance_local(simulation_data, error_multipliers[1], SYSTEMATIC_ERROR_THRESHOLD, score_multiplier=1.0)
    sim_test3_score, sim_test3_stats = compute_sim_test_performance_local(simulation_data, error_multipliers[2], SYSTEMATIC_ERROR_THRESHOLD, score_multiplier=1.0)
    sim_test4_score, sim_test4_stats = compute_sim_test_performance_local(simulation_data, error_multipliers[3], SYSTEMATIC_ERROR_THRESHOLD, score_multiplier=1.0)
    sim_test5_score, sim_test5_stats = compute_sim_test_performance_local(simulation_data, error_multipliers[4], SYSTEMATIC_ERROR_THRESHOLD, score_multiplier=1.0)
    sim_test6_score, sim_test6_stats = compute_sim_test_performance_local(simulation_data, error_multipliers[5], SYSTEMATIC_ERROR_THRESHOLD, score_multiplier=1.0)
    sim_total_test_score = sim_test1_score + sim_test2_score + sim_test3_score + sim_test4_score + sim_test5_score + sim_test6_score

    sim_results = {
        "test_name": [TEST_NAME],
        "type": ["sim"],  # Simülasyon çıktısı için
        "window_size": [window_size],
        "upper_limit": [upper_limit],
        "lower_limit": [lower_limit],
        "winsor_lower": [winsor_lower],
        "winsor_upper": [winsor_upper],
        "ewma_alpha": [ewma_alpha],
        "systematic_threshold": [SYSTEMATIC_ERROR_THRESHOLD],
        "sim_train_FAR": [sim_far_value],
        "real_konrol_upper": [sim_real_control_upper],
        "real_konrol_lower": [sim_real_control_lower],
        "sim_test1_score": [sim_test1_score],
        "sim_test1_mnped": [sim_test1_stats['mnped'] if sim_test1_stats is not None else None],
        "sim_test1_iqr": [sim_test1_stats['iqr'] if sim_test1_stats is not None else None],
        "sim_test1_npeds": [str(sim_test1_stats['npeds']) if sim_test1_stats is not None else None],
        "sim_test1_dropped_days": [sim_test1_stats['dropped_days'] if sim_test1_stats is not None else None],
        "sim_test1_non_alarm_day_count": [sim_test1_stats['non_alarm_day_count'] if sim_test1_stats is not None else None],
        "sim_test1_non_alarm_npeds": [str(sim_test1_stats['non_alarm_npeds']) if sim_test1_stats is not None else None],
        "sim_test2_score": [sim_test2_score],
        "sim_test2_mnped": [sim_test2_stats['mnped'] if sim_test2_stats is not None else None],
        "sim_test2_iqr": [sim_test2_stats['iqr'] if sim_test2_stats is not None else None],
        "sim_test2_npeds": [str(sim_test2_stats['npeds']) if sim_test2_stats is not None else None],
        "sim_test2_dropped_days": [sim_test2_stats['dropped_days'] if sim_test2_stats is not None else None],
        "sim_test2_non_alarm_day_count": [sim_test2_stats['non_alarm_day_count'] if sim_test2_stats is not None else None],
        "sim_test2_non_alarm_npeds": [str(sim_test2_stats['non_alarm_npeds']) if sim_test2_stats is not None else None],
        "sim_test3_score": [sim_test3_score],
        "sim_test3_mnped": [sim_test3_stats['mnped'] if sim_test3_stats is not None else None],
        "sim_test3_iqr": [sim_test3_stats['iqr'] if sim_test3_stats is not None else None],
        "sim_test3_npeds": [str(sim_test3_stats['npeds']) if sim_test3_stats is not None else None],
        "sim_test3_dropped_days": [sim_test3_stats['dropped_days'] if sim_test3_stats is not None else None],
        "sim_test3_non_alarm_day_count": [sim_test3_stats['non_alarm_day_count'] if sim_test3_stats is not None else None],
        "sim_test3_non_alarm_npeds": [str(sim_test3_stats['non_alarm_npeds']) if sim_test3_stats is not None else None],
        "sim_test4_score": [sim_test4_score],
        "sim_test4_mnped": [sim_test4_stats['mnped'] if sim_test4_stats is not None else None],
        "sim_test4_iqr": [sim_test4_stats['iqr'] if sim_test4_stats is not None else None],
        "sim_test4_npeds": [str(sim_test4_stats['npeds']) if sim_test4_stats is not None else None],
        "sim_test4_dropped_days": [sim_test4_stats['dropped_days'] if sim_test4_stats is not None else None],
        "sim_test4_non_alarm_day_count": [sim_test4_stats['non_alarm_day_count'] if sim_test4_stats is not None else None],
        "sim_test4_non_alarm_npeds": [str(sim_test4_stats['non_alarm_npeds']) if sim_test4_stats is not None else None],
        "sim_test5_score": [sim_test5_score],
        "sim_test5_mnped": [sim_test5_stats['mnped'] if sim_test5_stats is not None else None],
        "sim_test5_iqr": [sim_test5_stats['iqr'] if sim_test5_stats is not None else None],
        "sim_test5_npeds": [str(sim_test5_stats['npeds']) if sim_test5_stats is not None else None],
        "sim_test5_dropped_days": [sim_test5_stats['dropped_days'] if sim_test5_stats is not None else None],
        "sim_test5_non_alarm_day_count": [sim_test5_stats['non_alarm_day_count'] if sim_test5_stats is not None else None],
        "sim_test5_non_alarm_npeds": [str(sim_test5_stats['non_alarm_npeds']) if sim_test5_stats is not None else None],
        "sim_test6_score": [sim_test6_score],
        "sim_test6_mnped": [sim_test6_stats['mnped'] if sim_test6_stats is not None else None],
        "sim_test6_iqr": [sim_test6_stats['iqr'] if sim_test6_stats is not None else None],
        "sim_test6_npeds": [str(sim_test6_stats['npeds']) if sim_test6_stats is not None else None],
        "sim_test6_dropped_days": [sim_test6_stats['dropped_days'] if sim_test6_stats is not None else None],
        "sim_test6_non_alarm_day_count": [sim_test6_stats['non_alarm_day_count'] if sim_test6_stats is not None else None],
        "sim_test6_non_alarm_npeds": [str(sim_test6_stats['non_alarm_npeds']) if sim_test6_stats is not None else None],
        "sim_total_test_score": [sim_total_test_score],
        "ngen": [generation],
        "population_count": [pop_count]
    }
    sim_results_df = pd.DataFrame(sim_results)
    excel_filename_sim = f"{TEST_NAME}-w{window_size}-g{generation}-p{pop_count}-sim.xlsx"
    sim_results_df.to_excel(excel_filename_sim, index=False)

    print("\nSimülasyon Sonuçları:")
    print("En İyi Parametreler:", {
        "window_size": window_size,
        "upper_limit": upper_limit,
        "lower_limit": lower_limit,
        "winsor_lower": winsor_lower,
        "winsor_upper": winsor_upper,
        "ewma_alpha": ewma_alpha,
        "best_lambda": best_lambda,
        "real_konrol_upper": sim_real_control_upper,
        "real_konrol_lower": sim_real_control_lower
    })
    print(f"Simülasyon Train FAR: {sim_far_value:.2f} / 1000")
    print("Simülasyon Test Set Performansları:")
    print("Sim Test1 - Score: {:.2f}, Stats: {}".format(sim_test1_score, sim_test1_stats))
    print("Sim Test2 - Score: {:.2f}, Stats: {}".format(sim_test2_score, sim_test2_stats))
    print("Sim Test3 - Score: {:.2f}, Stats: {}".format(sim_test3_score, sim_test3_stats))
    print("Sim Test4 - Score: {:.2f}, Stats: {}".format(sim_test4_score, sim_test4_stats))
    print("Sim Test5 - Score: {:.2f}, Stats: {}".format(sim_test5_score, sim_test5_stats))
    print("Sim Test6 - Score: {:.2f}, Stats: {}".format(sim_test6_score, sim_test6_stats))
    print(f"Simülasyon Toplam Test Score: {sim_total_test_score:.2f}")


def run_genetic_algorithm():
    population = toolbox.population(n=POPULATION_SIZE)


    invalid_ind = [ind for ind in population if not ind.fitness.valid]
    fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
    for ind, fit in zip(invalid_ind, fitnesses):
        ind.fitness.values = fit

    for gen in range(1, GENERATION_COUNT + 1):
        print(f"Generation: {gen}/{GENERATION_COUNT}, Population: {len(population)}")
        # Seçim
        offspring = toolbox.select(population, len(population))
        offspring = list(map(toolbox.clone, offspring))


        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            if np.random.random() < CX_PROB:
                toolbox.mate(child1, child2)
                del child1.fitness.values
                del child2.fitness.values


        for mutant in offspring:
            if np.random.random() < MUT_PROB:
                toolbox.mutate(mutant)
                del mutant.fitness.values


        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
        for ind, fit in zip(invalid_ind, fitnesses):
            ind.fitness.values = fit

        population[:] = offspring

        if gen in CHECKPOINT_GENERATIONS:
            best_ind = tools.selBest(population, 1)[0]
            checkpoint_evaluation(gen, best_ind, len(population))
            print(f"Generation {gen} checkpoint evaluated.")

    best_individual = tools.selBest(population, 1)[0]
    return best_individual, GENERATION_COUNT, len(population)

if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()
    pool = multiprocessing.Pool()
    toolbox.register("map", pool.map)
    best_solution, ngen, pop_count = run_genetic_algorithm()
    pool.close()
    pool.join()


    window_size = int(round(best_solution[0]))
    upper_limit = best_solution[1]
    lower_limit = best_solution[2]
    winsor_lower = best_solution[3]
    winsor_upper = best_solution[4]
    ewma_alpha = best_solution[5]


    temp = apply_winsorization(train_set.copy(), winsor_lower, winsor_upper)
    shift_val = temp['result_final'].min()
    train_processed, best_lambda = apply_boxcox(temp, lambda_value=None)
    train_processed['EWMA'] = calculate_ewma(train_processed, window_size, ewma_alpha)
    train_processed['Alarm'] = ((train_processed['EWMA'] > upper_limit) | (train_processed['EWMA'] < lower_limit)).astype(int)
    false_alarms = train_processed['Alarm'].sum()
    far_value = (false_alarms / len(train_processed)) * 1000

    final_real_control_upper = inv_boxcox(upper_limit, best_lambda) + shift_val - 1
    final_real_control_lower = inv_boxcox(lower_limit, best_lambda) + shift_val - 1

    print("\nFinal Best Parameters:")
    print({
        "window_size": window_size,
        "upper_limit": upper_limit,
        "lower_limit": lower_limit,
        "winsor_lower": winsor_lower,
        "winsor_upper": winsor_upper,
        "ewma_alpha": ewma_alpha,
        "best_lambda": best_lambda,
        "real_konrol_upper": final_real_control_upper,
        "real_konrol_lower": final_real_control_lower,
        "train_day_count": TRAIN_DAY_COUNT,
        "test_day_count": TEST_DAY_COUNT
    })
    print(f"Final Train FAR: {far_value:.2f} / 1000")


