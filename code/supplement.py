"""Tables of the Supplementary Materials. step7_tables.py calls write()."""
import re, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm
import config as C, engine as E, inference as I

ALL = "All nine countries"
MODELS = [("all", "All cases"), ("random", "Random cases"), ("disclosed", "Disclosed cases"), ("corrected approved 40", "Corrected, 40% surveyed")]
CONTENT = {"H1": "H1. Never-told women, disclosed cases minus random cases", "H2": "H2. Change for never-told women minus change for women who told",
           "H3a": "H3a. In a union compared with separated or divorced", "H3b": "H3b. No paid work for cash compared with paid work for cash",
           "H3c": "H3c. No say in household decisions compared with a say in at least one decision",
           "H4": "H4. Never-told women, gain from the correction minus the gain when telling is random, 40% of women surveyed"}
SHORT = {"H1": "H1", "H2": "H2", "H3 union": "H3a", "H3 nocash": "H3b", "H3 nosay": "H3c", "H4 above random telling, corrected approved 40": "H4"}
PREDICTORS = [  # name in the data, label, DHS variables, categories
    ("p_age", "Age", "V013", "Five-year groups from 15–19 to 45–49"),
    ("p_school", "Schooling", "V106", "None, primary, secondary, higher"),
    ("p_literacy", "Reading ability", "V155, V106", "Cannot read, reads part of a sentence, reads a whole sentence, other (no card in the language of the woman, or visually impaired). Women with secondary or higher schooling who were not given the reading test count as able to read"),
    ("p_wealth", "Wealth quintile", "V190", "Poorest, poorer, middle, richer, richest within the survey"),
    ("p_urban", "Place of residence", "V025", "Urban, rural"),
    ("p_marital", "Marital status", "V501", "In a union (married or living with a partner), widowed, separated or divorced, never married"),
    ("p_union_age", "Age at first union", "V511", "Under 15, 15–17, 18–20, 21 or older, not married"),
    ("p_children", "Children ever born", "V201", "0, 1, 2, 3, 4 or more"),
    ("p_pregnant", "Pregnant at the interview", "V213", "Yes, no"),
    ("p_work", "Work", "V714, V741", "Works for cash, works without cash, not working"),
    ("p_say", "Say in household decisions", "V743A, V743B, V743D", "Number of three decisions (own health care, large purchases, visits to family) that a woman makes alone or jointly. None, one, two, three, not in a union"),
    ("p_beating", "Agrees that a husband may beat his wife", "V744A–V744E", "Number of five reasons accepted. 0, 1–2, 3–5"),
    ("p_newspaper", "Reads a newspaper", "V157", "At least once a week, less often or never"),
    ("p_radio", "Listens to the radio", "V158", "At least once a week, less often or never"),
    ("p_tv", "Watches television", "V159", "At least once a week, less often or never"),
    ("p_care_permission", "Permission to seek health care", "V467B", "Big problem, not a big problem"),
    ("p_care_money", "Money for health care", "V467C", "Big problem, not a big problem"),
    ("p_care_distance", "Distance to a health facility", "V467D", "Big problem, not a big problem"),
    ("p_care_alone", "Going to a health facility alone", "V467F", "Big problem, not a big problem"),
    ("p_partner_age", "Age difference from the husband or partner", "V730, V012", "Husband or partner the same age or younger, 1–4, 5–9, 10 or more years older, not in a union"),
    ("p_partner_school", "Schooling of the husband or partner", "V701", "None, primary, secondary, higher, not married"),
    ("p_partner_work", "Work of the husband or partner", "V705", "Working, not working, not married"),
    ("q_drink", "Husband or partner drinks alcohol", "D113, D114", "Second set only. Does not drink, drinks, often drunk, not married"),
    ("q_control", "Controlling behaviour of the husband or partner", "D101A–D101E", "Second set only. Number of five behaviours. 0, 1–2, 3–5, not married"),
    ("q_father", "Father beat mother", "D121", "Second set only. Yes, no")]
PLAB = {p[0]: p[1] for p in PREDICTORS}
OUTCOMES = [
    ("Sexual violence by a husband or partner", "D105H, D105I, D105K, D130B", "Ever physically forced to have sexual intercourse, or ever forced to perform another sexual act, by the current, most recent or an earlier husband or partner. D105K counts only when the label in the survey file describes a forced sexual act"),
    ("Sexual violence by another person", "D124, D125", "Ever forced to have sexual intercourse or to perform a sexual act by a person other than a husband or partner"),
    ("Sexual violence", "All variables above", "Yes when a woman reported either form of sexual violence"),
    ("Told someone", "D119 series, D128", "Yes when a woman sought help from any person or service, or told any person, family and friends included. Fighting back is not counted"),
    ("Told a formal source", "D119XB, D119XE, D119XG, D119XH", "Yes when a woman sought help from a social service organisation, the police, a lawyer or a doctor. Help from a source that the data file does not record is not counted. Local sources that only some surveys record are not counted either, namely village chiefs (Cambodia 2021–22), government officials (Philippines 2008), barangay (village) centres (Philippines 2022), and safe homes and judicial committees (Nepal 2022). With the local sources, the percentage in Table 1 of the paper would be 14.3% instead of 6.8% in Cambodia 2021–22, 9.0% instead of 6.7% in the Philippines 2008, 10.0% instead of 6.8% in the Philippines 2022 and 3.1% instead of 2.6% in Nepal 2022"),
    ("Never told anyone", "D119 series, D128", "Yes when a woman who experienced sexual violence neither sought help nor told any person"),
    ("Sexual violence only", "D105A–D105G, D105J, D115Y, D118Y, D130A", "Yes when a woman reported sexual violence and no physical violence by any person"),
    ("Paid work for cash in the past 12 months", "V731, V741", "Yes when a woman worked in the past 12 months and was paid in cash or in cash and kind"),
    ("No say in household decisions", "V743A, V743B, V743D", "Yes when a woman in a union makes none of three decisions alone or jointly")]
USED = {"forced sexual act": "Forced sexual act", "physical act": "Physical violence", "attempt, not counted": "Attempt or threat, not counted as sexual violence",
        "source of help": "Person or service asked for help", "fought back, not counted": "Fought back, not counted as telling"}
CHECKS = [  # file, title, note
    ("sexual_violence_only", "women with sexual violence only", "Women who experienced physical violence as well as sexual violence are excluded from the cases, because DHS surveys ask about telling once for all types of violence."),
    ("partner_violence", "sexual violence by a husband or partner only", "The sample is women who were ever in a union, and sexual violence by any other person is not counted."),
    ("partner_violence_common_questions", "sexual violence by a husband or partner, questions asked in all 18 surveys", "Sexual violence is measured only with variables D105H and D105I, which every survey includes."),
    ("formal_sources", "telling a formal source", "Disclosed cases are women who sought help from the police, a lawyer, a doctor or a social service organisation. Never told anyone means in this table that a woman did not tell a formal source, and most of the women told a relative or a friend or told nobody."),
    ("formal_sources_india", "telling a formal source, India alone", "Disclosed cases are women in the three surveys of India who sought help from the police, a lawyer, a doctor or a social service organisation. Never told anyone means in this table that a woman did not tell a formal source."),
    ("latest_survey", "latest survey of every country", "The sample is the most recent survey of every country."),
    ("india_alone", "India alone", "The sample is the three surveys of India."),
    ("without_india", "all countries except India", "The three surveys of India are excluded."),
    ("population_weights", "countries weighted by population", "The weight of a country is proportional to the number of women aged 15–49 in the World Bank population data."),
    ("never_told_excluded_from_training", "women who never told anyone excluded from training", "The disclosed-cases model learns from disclosed cases and women without sexual violence. Women who never told anyone are excluded from training and still receive a risk rank."),
    ("trees_forest", "random forests", "A random forest replaces the elastic-net logistic regression in all models. The forests are not fitted again in the bootstrap samples, and the standard errors therefore exclude the variation that comes from training. Table S67 reports standard errors from forests trained again in every bootstrap sample."),
    ("trees_boosting", "gradient-boosted trees", "Gradient-boosted trees replace the elastic-net logistic regression in all models. The trees are not fitted again in the bootstrap samples, and the standard errors therefore exclude the variation that comes from training. Table S67 reports standard errors from trees trained again in every bootstrap sample."),
    ("second_predictor_set", "three more characteristics", "The models also use alcohol use and controlling behaviour of the husband or partner and whether the father of a woman beat her mother."),
    ("eight_countries_to_ninth", "training on eight countries and testing on the ninth", "The models for a country are trained on the other eight countries and hold no survey indicators.")]
LATER = [  # checks added after the first review, with table numbers after the tables that existed
    ("weaker_penalty", "a penalty ten times smaller", "The penalties of the risk models and of the model of telling are one tenth of the penalties chosen by cross-validation."),
    ("stronger_penalty", "a penalty ten times larger", "The penalties of the risk models and of the model of telling are ten times the penalties chosen by cross-validation."),
    ("cases_within_type_of_violence", "random cases selected within type of violence", "The random cases are selected separately among women with sexual violence only and among women with both sexual and physical violence. The two models therefore have the same number of cases of either type in every survey and fold."),
    ("no_marital_status", "models without marital status", "The models exclude the six predictors that show whether a woman is married, which are marital status, age at first union, the final say in household decisions, and the age, the schooling and the work of the husband or partner.")]
CHECK_NOTE = (" Change is the risk rank in the disclosed-cases model minus the risk rank in the random-cases model. Difference is the change for women who never told anyone minus the change for women who told someone. "
              "Gain is the risk rank of women who never told anyone in the corrected model minus the rank in the disclosed-cases model. H4 is the gain minus the average gain when the women who told someone are selected at random. Bootstrap standard errors are in parentheses. The standard errors for surveys of 10% and 20% of women use 200 bootstrap samples.")
CORRECTIONS = [("corrected approved 40", "Correction in the paper"), ("corrected weights 40", "Weights only"), ("corrected answers 40", "Survey answers and disclosed cases, no weights"), ("corrected survey 40", "Survey answers only, no disclosed cases"),
               ("corrected unbiased 40", "Unbiased risk estimator (Bekker et al., 2020)"), ("corrected constant 40", "Constant probability of telling (Elkan and Noto, 2008)")]
POWER = Path(__file__).with_name("power_results.csv")          # written by power.py table


def num(x, k=2):
    return "" if pd.isna(x) else f"{round(float(x), k) + 0.0:,.{k}f}".replace("-", "−")          # + 0.0 turns −0.0 into 0.0


def pv(p):
    return "" if pd.isna(p) else "< .001" if p < 0.0005 else "> .999" if p >= 0.9995 else f"{p:.3f}".removeprefix("0")          # APA style, no zero before the decimal point


def es(t, s, k=2):
    """Estimate with the standard error in parentheses."""
    return "" if s not in t.index or pd.isna(t.estimate[s]) else f"{num(t.estimate[s], k)} ({num(t.se[s], k)})"


def term(x):
    p, _, v = x.partition("=")
    if p == "p_union_age" and v == "None":          # 14 women in the two surveys of India have V511 = 0
        return PLAB[p], "Implausible, 0"
    if p == "file":
        return "Survey", {s[0]: f"{s[2]} {s[4]}" for s in C.SURVEYS}[v]
    return ("Intercept", "") if p == "intercept" else (PLAB[p], re.sub(r"(?<=\d)-(?=\d)", "–", v[:1].upper() + v[1:]))


def places(c):
    return "" if c is None else f"|{c}"


def shares(t, est):
    """Standard errors for 10% and 20% of women surveyed come from the check that repeats the bootstrap for those shares."""
    f = C.TAB / "check_other_shares_surveyed.csv"
    if f.exists():
        x = pd.read_csv(f, index_col=0)
        x = x.loc[[i for i in x.index if i not in t.index and i in est.index], ["se"]]
        x["estimate"] = est[x.index]
        x["low"], x["high"] = x.estimate - 1.96 * x.se, x.estimate + 1.96 * x.se
        x["p"] = 2 * norm.sf((x.estimate / x.se).abs())
        t = pd.concat([t, x])
    return t


def write(save, t, h, est, wmean, W):
    n = iter(range(1, 90))
    s = lambda: f"table_S{next(n)}"
    read = lambda f, **k: pd.read_csv(C.TAB / f, **k)
    name = {x[0]: f"{x[2]} {x[4]}" for x in C.SURVEYS}
    # Part 1. Data
    lab = read("log_variable_labels.csv")
    lab["use"] = lab.used_as.map(USED)
    x = lab.pivot_table(index=["use", "variable"], columns="file", values="label", aggfunc="first").notna()
    x = x.reindex(columns=[f[0] for f in C.SURVEYS], fill_value=False).replace({True: "Yes", False: ""}).rename(columns=name).reset_index()
    save(s(), x.rename(columns={"use": "Use in the study", "variable": "DHS variable"}), "Questions on violence and telling in the 18 surveys",
         "Yes marks a question in the data file of a survey.")
    x = lab.groupby(["use", "variable", "label"], sort=False).file.agg(lambda f: "; ".join(name[i] for i in f)).reset_index()
    x["file"] = x.file.where(x.file.str.count(";") < len(C.SURVEYS) - 1, "All 18 surveys")
    save(s(), x.rename(columns={"use": "Use in the study", "variable": "DHS variable", "label": "Label in the data file", "file": "Surveys"}),
         "Labels of the questions on violence and telling", "Labels are printed as they appear in the DHS data files. CS marks a question that a country added to the standard questionnaire.")
    save(s(), pd.DataFrame(OUTCOMES, columns=["Measure", "DHS variables", "Definition"]), "Definitions of sexual violence, telling and the measures in the regression", "DHS variables are the names in the Individual Recode files.")
    save(s(), pd.DataFrame([p[1:] for p in PREDICTORS], columns=["Predictor", "DHS variables", "Categories"]), "Predictors in the risk models",
         "A missing answer has its own category. No predictor asks about violence that a woman experienced herself. The models also hold an indicator for every survey.")
    x = read("log_sample_steps.csv")
    x["Survey"] = x.file.map({f[0]: f[4] for f in C.SURVEYS})
    x = x[["country", "Survey", "interviewed", "sexual_violence", "sexual_only", "violence_missing", "telling_missing", "help_source_unknown", "zero_weight", "analysed"]]
    x = pd.concat([x.iloc[:, :2], x.iloc[:, 2:].map(lambda v: "" if pd.isna(v) else f"{int(v):,}")], axis=1)
    save(s(), x.set_axis(["Country", "Survey", "Women interviewed about violence", "Women with sexual violence", "Women with sexual violence only", "No answer on sexual violence", "No answer on telling", "Sought help, source not recorded", "Survey weight of zero", "Women analysed"], axis=1),
         "Number of women at every step", "Numbers are not weighted. In the Philippines 2008 survey, women who fought back and gave no source of help were not asked whether they had told anyone, and such women have no answer on telling. "
         "Women who sought help from a source that the data file does not record count as women who told someone.")
    m = read("log_missing_answers.csv", index_col=0).rename(columns=name)
    m = m.map(lambda v: num(v, 1)).reset_index(names="Predictor")
    m["Predictor"] = m.Predictor.map(PLAB)
    save(s(), m, "Missing answers by characteristic and survey (%)", "The denominator is all women interviewed about violence in a survey.")
    if (C.TAB / "comparison_with_published.csv").exists():
        x = read("comparison_with_published.csv")
        out = pd.DataFrame({"Survey": x.file.map(name), "Women interviewed": x.women.map(lambda v: num(v, 0)),
                            "Sexual violence, %, definition of the study": x.prevalence_study.map(lambda v: num(v, 1))})
        for c, l, k in (("prevalence", "Sexual violence, %", 1), ("both_never", "Physical and sexual violence, never told, %", 1), ("both_help", "Physical and sexual violence, sought help, %", 1),
                        ("only_never", "Sexual violence only, never told, %", 1), ("only_help", "Sexual violence only, sought help, %", 1)):
            out[l + ", DHS definition"], out[l + ", DHS table"] = x[f"{c}_dhs"].map(lambda v: num(v, k)), x[f"{c}_published"].map(lambda v: num(v, k))
        save(s(), out, "Coded data compared with the tables of the DHS Program", "Percentages use survey weights. The columns headed DHS table hold values from the DHS Program indicator database, and the columns headed DHS definition were calculated from the data files. "
             "The DHS definition counts forced first intercourse as sexual violence and fighting back as seeking help, and the study does neither. Forced first intercourse was asked about in Nepal 2011, the Philippines 2008 and Timor-Leste 2009–10. "
             "The DHS table for sexual violence only in Nepal 2011 excludes women whose only answer concerned forced first intercourse. In the columns for the study, women with sexual violence but no answer on telling someone count as women without sexual violence, and Table 1 of the paper excludes the women without an answer. An empty entry means that the DHS Program gives no value.")
    # Part 2. Models
    x, best = read("tuning.csv"), json.loads((C.TAB / "tuning.json").read_text())
    goal = {"all": "All cases", "disclosed": "Disclosed cases", "random": "Random cases", "telling": "Telling among women with sexual violence"}
    x = x.assign(label=x.label.map(lambda v: goal.get(v, v)), lam=x.lam.map(lambda v: f"{v:.2g}"), loss=x.loss.map(lambda v: num(v, 5)))
    x = x.pivot(index=["a", "lam"], columns="label", values="loss").reset_index().sort_values(["a", "lam"], key=lambda c: c.astype(float))
    save(s(), x.rename(columns={"a": "Share of the absolute-value penalty", "lam": "Penalty"}), "Prediction error in five-fold cross-validation for every penalty",
         "Values are the average logistic loss for women in the cross-validation group that was not used for training. A smaller value means a more accurate prediction. The penalty is a weighted average of the sum of absolute coefficients and the sum of squared coefficients.")
    x = read("coefficients.csv")
    a = pd.DataFrame(x.term.map(term).tolist(), columns=["Predictor", "Category"])
    for c, l in goal.items():
        if c in x:
            a[l] = x[c].map(lambda v: num(v, 3))
    save(s(), a, "Coefficients of the models fitted to all women", "Coefficients are in log odds. The elastic-net penalty moves coefficients towards zero, so every category of a predictor has a coefficient and no category is a reference. In the surveys of India 2015–16 and 2019–21, 14 women had an implausible age at first union of 0. The random-cases column comes from one random draw.")
    q = pd.read_parquet(C.DATA / "scores.parquet")
    rows = []
    for v, l, y in (("all", "All cases", q.sv), ("disclosed", "Disclosed cases", q.told)):
        b = pd.qcut(q[f"p_{v}"].rank(method="first"), 10, labels=False)
        for k, z in q.assign(y=y.astype(float)).groupby(b):
            rows.append({"Model": l, "Tenth of predicted probability": k + 1, "Predicted, %": num(100 * wmean(z[f"p_{v}"], z.weight)), "Observed, %": num(100 * wmean(z.y, z.weight))})
    save(s(), pd.DataFrame(rows), "Predicted and observed shares of women in tenths of predicted probability",
         "The observed share is the share of women with sexual violence for the all-cases model and the share of women with disclosed sexual violence for the disclosed-cases model. The first tenth has the lowest predicted probability.")
    for title, key, note in (
            ("Accuracy of the models in ranking women", "auc", "Values are areas under the receiver operating characteristic curve (AUC). The AUC is the probability that a woman who experienced sexual violence has a higher predicted risk than a woman who did not. A value of 0.5 is no better than chance."),
            ("Average risk rank of women who never told anyone", "rank never told", "The risk rank runs from 0 for the lowest predicted risk in a country to 100 for the highest."),
            ("Average risk rank of women who told someone", "rank told", "The risk rank runs from 0 for the lowest predicted risk in a country to 100 for the highest."),
            ("Women who never told anyone found when 10% of women are flagged, %", "flagged 10, never told", "Flagged women are the 10% of women in a country with the highest predicted risk."),
            ("Women who never told anyone found when 20% of women are flagged, %", "flagged 20, never told", "Flagged women are the 20% of women in a country with the highest predicted risk."),
            ("Women who told someone found when 10% of women are flagged, %", "flagged 10, told", "Flagged women are the 10% of women in a country with the highest predicted risk."),
            ("Women who told someone found when 20% of women are flagged, %", "flagged 20, told", "Flagged women are the 20% of women in a country with the highest predicted risk.")):
        k = 3 if key == "auc" else 1
        rows = [{"Country": c or ALL, **{l: num(est.get(f"{key}, {v}{places(c)}"), k) for v, l in MODELS}} for c in [None] + C.COUNTRIES]
        save(s(), pd.DataFrame(rows), f"{title}, by country and model", note)
    # Part 3. Hypothesis tests
    f = pd.DataFrame({"Hypothesis": h.hypothesis.map(CONTENT), "Expected sign": h.expected_sign.map({-1: "Negative", 1: "Positive"}), "Estimate": h.estimate.map(num), "SE": h.se.map(num),
                      "95% CI": [f"[{num(r.low)}, {num(r.high)}]" for r in h.itertuples()], "p": h.p.map(pv), "Holm-adjusted p": h.p_holm.map(pv),
                      "p, telling at random": h.p_placebo.map(pv), "Bootstrap mean minus estimate": h["shift"].map(num), "Supported": h.supported.map({True: "Yes", False: "No"})})
    save(s(), f, "All six hypothesis tests", "Estimates are differences in risk rank on a scale from 0 to 100. SE is the standard error and CI the confidence interval from bootstrap samples of primary sampling units. The Holm adjustment is for six tests. The p-value for telling at random compares the estimate with 100 estimates obtained when telling is assigned at random. The p-value is two-sided and equals (1 + k)/101, where k is the number of random estimates that are at least as far from the average of the 100 random estimates as the estimate in the table. With 100 selections, the smallest possible p-value is .0099 before and .059 after the Holm adjustment. A hypothesis is supported when the Holm-adjusted p-value is below 0.05 and the estimate has the expected sign.")
    q = pd.read_csv(POWER, keep_default_na=False)          # one scenario is called null
    q = q[q.tests == "paper"].set_index(["scenario", "hypothesis"])
    share = lambda sc, a: f"{round(q.loc[(sc, a), 'power_holm'] * q.loc[(sc, a), 'data_sets'] / 100)} of {int(q.loc[(sc, a), 'data_sets'])}"
    rows = [(CONTENT[a], "None assumed" if a == "H3c" else num(abs(q.loc[("published", a), "mean"]), 1), share("published", a), share("half", a)) for a in CONTENT]
    none = q.loc[("null", "H1")]
    save(s(), pd.DataFrame(rows, columns=["Hypothesis", "Average simulated difference, points of risk rank", "Simulated data sets that support the hypothesis",
                                          "Simulated data sets that support the hypothesis when women differ half as much in telling someone"]),
         "Statistical power calculated before the data were opened", f"A simulated data set supports a hypothesis when the Holm-adjusted p-value is below 0.05 and the estimate has the expected sign. When women do not differ in telling someone, {round(none.any_holm * none.data_sets / 100)} of {int(none.data_sets)} simulated data sets have at least one statistically significant result.")
    rows = [{"Characteristic": g, **{c or ALL: es(t, f"change, {g}{places(c)}", 1) for c in [None] + C.COUNTRIES}} for g, *_ in E.GROUPS]
    save(s(), pd.DataFrame(rows), "Change in the risk rank of women who never told anyone, by characteristic and country",
         "Change is the risk rank in the disclosed-cases model minus the risk rank in the random-cases model. Standard errors are in parentheses. An empty entry means that the survey interviewed no women with the characteristic about violence.")
    for q in (10, 20):
        rows = [{"Country": c or ALL, **{l: es(t, f"change flagged {q}, {v}{places(c)}") for l, v in (("Never told anyone", "never told"), ("Told someone", "told"), ("Difference", "difference"))},
                 "p, difference": pv(t.p.get(f"change flagged {q}, difference{places(c)}"))} for c in [None] + C.COUNTRIES]
        save(s(), pd.DataFrame(rows), f"Change in the share of women found when {q}% of women are flagged",
             "Change is the share in the disclosed-cases model minus the share in the random-cases model, in percentage points. Standard errors are in parentheses. The p-values are not adjusted for multiple testing.")
    pc = [int(100 * v) for v in C.SHARES]
    rows = [{"Country": c or ALL, **{f"{v}% of women surveyed": es(t, f"H4 above random telling, corrected approved {v}{places(c)}") for v in pc}} for c in [None] + C.COUNTRIES]
    save(s(), pd.DataFrame(rows), "Gain in the risk rank of women who never told anyone above the gain when telling is random, by country",
         "Gain is the risk rank in the corrected model minus the risk rank in the disclosed-cases model. Every number is the gain minus the average gain when the women who told someone are selected at random. Standard errors are in parentheses. H4 is the test for all nine countries with 40% of women surveyed.")
    for q in (10, 20):
        rows = [{"Country": c or ALL, **{f"{v}% of women surveyed": es(t, f"gain flagged {q}, corrected approved {v}{places(c)}") for v in pc}} for c in [None] + C.COUNTRIES]
        save(s(), pd.DataFrame(rows), f"Gain in the share of never-told women found when {q}% of women are flagged",
             "Gain is the share in the corrected model minus the share in the disclosed-cases model, in percentage points. Standard errors are in parentheses.")
    p = read("placebo_draws.csv")
    if (C.TAB / "placebo_gain.csv").exists():
        p["H4, corrected approved 40"] = read("placebo_gain.csv")["corrected approved 40"].reindex(p.index)
    label = {**{k: CONTENT[v] for k, v in SHORT.items()}, "H4, corrected approved 40": "Gain of never-told women, corrected minus disclosed cases, 40% of women surveyed"}
    rows = [{"Estimate": label[c], "Estimate in the paper": num(t.estimate[c]), "Mean": num(p[c].mean()), "SD": num(p[c].std()), "2.5th percentile": num(p[c].quantile(.025)),
             "97.5th percentile": num(p[c].quantile(.975)), "Random draws": int(p[c].notna().sum())} for c in label if c in p]
    save(s(), pd.DataFrame(rows), "Estimates when telling is assigned at random", "In every random draw, the number of women who told someone in a survey and cross-validation group is the observed number, and the women are selected at random from all women with sexual violence. "
         "The mean gain can differ from zero, because the corrected model also learns from the survey answers of additional women. H4 is the gain in the paper minus the mean gain in the last row.")
    if (C.TAB / "learning_curve.csv").exists():
        x = read("learning_curve.csv").groupby("share")[["gain", "rank", "flagged10", "flagged20"]].agg(["mean", "std"])
        rows = [{"Women surveyed": f"{100 * i:.0f}%", **{l: f"{num(r[(c, 'mean')], k)}" + ("" if pd.isna(r[(c, 'std')]) else f" ({num(r[(c, 'std')], k)})") for c, l, k in
                (("gain", "Gain in risk rank", 2), ("rank", "Risk rank", 1), ("flagged10", "Found when 10% are flagged, %", 1), ("flagged20", "Found when 20% are flagged, %", 1))}} for i, r in x.iterrows()]
        save(s(), pd.DataFrame(rows), "Women who never told anyone, by the share of women surveyed for the correction", "Values are averages over random selections of the surveyed women, with standard deviations in parentheses. With 100% of women surveyed, no random selection is made.")
    # Part 4. Sensitivity checks
    def check_table(s, c, a, b, x):
        rows = [{"Country": k or ALL, **{l: es(x, i + places(k)) for i, l in (("H1", "Change, never told"), ("change told", "Change, told"), ("H2", "Difference"), ("H4, corrected approved 40", "Gain after the correction"), ("H4 above random telling, corrected approved 40", "Gain above random telling (H4)"))},
                 "AUC, disclosed cases": num(x.estimate.get(f"auc, disclosed{places(k)}"), 3), "AUC, random cases": num(x.estimate.get(f"auc, random{places(k)}"), 3)}
                for k in [None] + C.COUNTRIES if k is None or f"H1|{k}" in x.index]
        if len(rows) == 2:                                   # one country
            rows = rows[1:]
        elif len(rows) < 10:
            rows[0]["Country"] = "All countries in the sample"
        size = f" The sample has {int(x.women.iloc[0]):,} women, {int(x.cases.iloc[0]):,} women with sexual violence and {int(x.told.iloc[0]):,} disclosed cases." if "women" in x else ""
        save(s, pd.DataFrame(rows), f"Sensitivity check with {a}" if c.startswith(("trees", "three", "second", "weaker", "stronger")) else f"Sensitivity check, {a}",
             b + size + (" An empty entry means that the sample has no women with sexual violence in the country, or none who told someone." if any(v == "" for q in rows for v in q.values()) else "") + CHECK_NOTE)
    have = [(c, a, b) for c, a, b in CHECKS + LATER if (C.TAB / f"check_{c}.csv").exists()]
    got = {c: read(f"check_{c}.csv", index_col=0) for c, _, _ in have}
    rows = [{"Analysis": "Estimates in the paper", **{l: es(t, k) for k, l in SHORT.items()}}]
    rows += [{"Analysis": a[:1].upper() + a[1:], **{l: es(got[c], k) for k, l in SHORT.items()}} for c, a, _ in have]
    save(s(), pd.DataFrame(rows), "All six estimates in every sensitivity check", "Bootstrap standard errors are in parentheses, from 1,000 bootstrap samples for the estimates in the paper and for the two rows with random forests and gradient-boosted trees, and from 200 bootstrap samples for the other sensitivity checks. In the two rows with random forests and gradient-boosted trees, the trees are not trained again in the bootstrap samples, and the standard errors exclude the variation between trained models. Table S67 shows standard errors from bootstrap samples in which the trees are trained again. The estimates are differences in risk rank on a scale from 0 to 100. H1, H2, H3a, H3b and H3c are expected to be negative and H4 is expected to be positive.")
    for c, a, b in have:
        if (c, a, b) in CHECKS:
            check_table(s(), c, a, b, got[c])
    f = C.TAB / "check_other_corrections.csv"
    if f.exists():
        x = pd.read_csv(f, index_col=0)
        x = pd.concat([x, t.loc[[i for i in t.index if i not in x.index]]])
        rows = [{"Country": c or ALL, **{l: es(x, f"H4 above random telling, {v}{places(c)}") for v, l in CORRECTIONS}} for c in [None] + C.COUNTRIES]
        save(s(), pd.DataFrame(rows), "Gain in the risk rank of women who never told anyone above the gain when telling is random, for six corrections",
             "All corrections use a survey of 40% of women. Every number is the gain minus the average gain when the women who told someone are selected at random. Weights only gives disclosed cases a weight equal to the inverse of the estimated probability of telling and does not use the survey answers as training cases. Survey answers and disclosed cases, no weights, adds the answers of surveyed women to the disclosed cases. Survey answers only learns from the surveyed women and from no disclosed case of any other woman. "
             "Bootstrap standard errors are in parentheses.")
    # Part 5. Reporting
    x = pd.read_csv(C.ROOT / "code" / "tripod_ai_items.csv") if (C.ROOT / "code" / "tripod_ai_items.csv").exists() else pd.read_csv(__file__.replace("supplement.py", "tripod_ai_items.csv"))
    where = pd.read_csv(__file__.replace("supplement.py", "tripod_ai_where.csv"), dtype=str).set_index("item")["where"]
    x["where"] = x["item"].astype(str).map(where)
    x["applies_to"] = x.applies_to.map({"D;E": "Development and evaluation", "D": "Development", "E": "Evaluation"}).fillna(x.applies_to)
    save(s(), x[["section", "topic", "item", "text", "applies_to", "where"]].set_axis(["Section", "Topic", "Item", "Requirement", "Applies to", "Where reported"], axis=1),
         "TRIPOD+AI checklist", "TRIPOD+AI is a reporting guideline for prediction models that use regression or machine learning (Collins et al., 2024).")
    # Part 6. Tables added after the first review, before the data were opened
    rows = []
    for g, *_ in E.GROUPS:
        r = {"Characteristic": g, "Risk rank, random cases": es(t, f"rank random, {g}", 1), "Change in risk rank": es(t, f"change, {g}", 1)}
        rows.append(r)
    save("table_S56", pd.DataFrame(rows), "Starting risk rank of women who never told anyone, by characteristic",
         "The starting risk rank is the average risk rank in the random-cases model. Change is the risk rank in the disclosed-cases model minus the starting risk rank. "
         "A group with a starting risk rank close to 100 can gain only a few points. Standard errors are in parentheses.")
    lab = {"union": "In a union", "nocash": "No paid work for cash", "nosay": "No say in household decisions", "schooling": "Years of schooling", "wealth": "Wealth quintile", "widowed": "Widowed", "never": "Never married"}
    rows = []
    for n in E.TERMS:
        a, b = f"H3 {n}", f"H3 log odds, {n}"
        rows.append({"Characteristic": lab[n], "Risk rank": num(t.estimate[a]), "SE": num(t.se[a]), "p": pv(t.p[a]), "Log odds": num(t.estimate[b], 3), "SE, log odds": num(t.se[b], 3), "p, log odds": pv(t.p[b])})
    save("table_S57", pd.DataFrame(rows), "Characteristics linked to the change in risk rank and to the change in log odds",
         "The outcome in the first three columns is the change in risk rank. The outcome in the last three columns is the change in the log odds of the predicted risk, which has no upper limit. "
         "Both regressions use women who never told anyone and an indicator for every survey. SE is the bootstrap standard error, and the p-values are not adjusted.")
    for number, (c, a, b) in zip((58, 59, 61, 62), LATER):
        if c in got:
            check_table(f"table_S{number}", c, a, b, got[c])
    k = "corrected approved 40"
    rows = [{"Country": c or ALL, "Gain": es(t, f"H4, {k}{places(c)}"), "Gain when telling is random": es(t, f"gain random telling, {k}{places(c)}"),
             "Gain above random telling (H4)": es(t, f"H4 above random telling, {k}{places(c)}"), "p, gain above random telling": pv(t.p.get(f"H4 above random telling, {k}{places(c)}"))} for c in [None] + C.COUNTRIES]
    save("table_S60", pd.DataFrame(rows), "Gain after the correction compared with the gain when telling is random, by country",
         "Gain is the risk rank of women who never told anyone in the corrected model minus the rank in the disclosed-cases model, with 40% of women surveyed. The gain when telling is random repeats the correction after the women who told someone are selected at random. "
         "Standard errors are in parentheses, and the p-values are not adjusted.")
    rows = [{"Characteristic": lab[n], **{k: v for title, s in (("All characteristics", f"tell {n}"), ("One characteristic at a time", f"tell alone, {n}"))
             for k, v in ((title, num(t.estimate[s], 1)), (title + ", SE", num(t.se[s], 1)), (title + ", p", pv(t.p[s])))}} for n in E.TERMS]
    save("table_S63", pd.DataFrame(rows), "Characteristics linked to telling someone, women with sexual violence",
         "Coefficients from weighted least squares with an indicator for every survey, in percentage points. The outcome is 100 for a woman who told someone and 0 for a woman who never told anyone. "
         f"The regression includes {W['never'] + W['told']:,} women with sexual violence, and {W['never_missing'] + W['told_missing']:,} women without an answer on one of the seven characteristics are excluded. "
         "One characteristic at a time means that the regression has the characteristic and the survey indicators, and also the indicators of marital status when the characteristic is no say in household decisions. SE is the bootstrap standard error, and the p-values are not adjusted.")
    if (C.TAB / "log_strata.csv").exists():
        x = read("log_strata.csv").set_index("file").reindex([f[0] for f in C.SURVEYS]).dropna().reset_index()
        whole = lambda v: "" if pd.isna(v) else f"{int(v):,}"
        cols = {"Country": x.file.map({f[0]: f[2] for f in C.SURVEYS}), "Survey": x.file.map({f[0]: f[4] for f in C.SURVEYS})}
        note = ""
        if (C.TAB / "log_sampling.csv").exists():
            r = read("log_sampling.csv").set_index("file").reindex(x.file).reset_index()
            for c, l in (("women", "Women"), ("units", "Primary sampling units"), ("strata", "Strata")):
                cols[f"{l}, data file"], cols[f"{l}, report"] = r[f"{c}_file"].map(whole), r[f"{c}_report"].map(whole)
            note = (" The columns “data file” count all women in the file, women outside the violence module included, and the columns “report” hold the totals in the final report of the survey (see Table S47). "
                    "Women are the women interviewed, and primary sampling units are the units with completed fieldwork. An empty entry means that I found no total in the final report. "
                    "The numbers of women in Afghanistan in 2015 and Timor-Leste in 2016 come from the DHS Program (ICF, 2026) instead of the final reports. The columns “violence module” count only women in the violence module.")
        cols["DHS variable for the strata"] = x.source
        if not note:
            cols["Strata, violence module"] = x.strata.map(whole)
        cols["Primary sampling units, violence module"], cols["Strata with one unit, violence module"] = x.units.map(whole), x.strata_with_one_unit.map(whole)
        save("table_S64", pd.DataFrame(cols), "Strata and primary sampling units in the 18 surveys",
             "Strata are taken from variable V022, from variable V023 when V022 is empty or has a single value, and from region and urban or rural residence when neither variable gives more than one stratum. Strata with one primary sampling unit are joined to one stratum within the survey before the bootstrap samples are drawn." + note)
    more = pd.read_csv(f, index_col=0) if (f := C.TAB / "check_other_corrections.csv").exists() else t.iloc[:0]
    x = pd.concat([t, more.loc[[i for i in more.index if i not in t.index]]])
    rows = []
    for k, l in [(f"corrected {v} {q}", name) for v, name in (("approved", "Correction in the paper"), ("survey", "Survey answers only, no disclosed cases")) for q in sorted(pc, reverse=True)] + [c for c in CORRECTIONS if c[0].split()[1] not in ("approved", "survey")]:
        if f"H4, {k}" in x.index:
            rows.append({"Correction": l, "Women surveyed": k.split()[-1] + "%", "Gain": es(x, f"H4, {k}"), "Gain when telling is random": num(x.estimate.get(f"gain random telling, {k}", np.nan)),
                         "Gain above random telling": es(x, f"H4 above random telling, {k}"), **{f"Gain in women found, {q}% flagged": es(x, f"gain flagged {q}, {k}", 1) for q in (10, 20)}})
    save("table_S65", pd.DataFrame(rows), "Gain of women who never told anyone, for every correction and share of women surveyed",
         "Gain is the risk rank of women who never told anyone in the corrected model minus the rank in the disclosed-cases model. The gain when telling is random repeats the correction after the women who told someone are selected at random. "
         "Gain in women found is the share of never-told women who are flagged by the corrected model minus the share who are flagged by the disclosed-cases model, in percentage points. Bootstrap standard errors are in parentheses.")
    if (f := C.TAB / "within_folds.csv").exists():          # post hoc analysis, step9_within_folds.py
        w, d = pd.read_csv(f, index_col=0), pd.read_csv(C.TAB / "within_folds_placebo_draws.csv")
        names = {"H1": "H1. Women who never told anyone, disclosed cases minus random cases", "H2": "H2. Change for women who never told anyone minus change for women who told someone",
                 "H3 union": "H3a. In a union compared with separated or divorced", "H3 nocash": "H3b. No paid work for cash compared with paid work",
                 "H3 nosay": "H3c. No say in household decisions compared with say", "H4 above random telling, corrected approved 40": "H4. Gain after the correction minus gain when telling is random"}
        rows = [{"Hypothesis": l, "Estimate, rank within country": num(t.estimate[s]), "SE, rank within country": num(t.se[s]), "p, rank within country": pv(t.p[s]),
                 "Estimate, rank within group": num(w.estimate[s]), "SE, rank within group": num(w.se[s]), "95% CI, rank within group": f"[{num(w.low[s])}, {num(w.high[s])}]", "p, rank within group": pv(w.p[s]),
                 "Average, telling at random": f"{num(d[s].mean())} ({num(d[s].std() / len(d) ** 0.5)})" if s in d else ""} for s, l in names.items()]
        save("table_S66", pd.DataFrame(rows), "Six estimates with risk ranks within a cross-validation group, post hoc analysis",
             "Rank within country is the risk rank of Table S18. Rank within group compares a woman only with women of her country who belong to the same cross-validation group. SE is the standard error and CI the confidence interval from 1,000 bootstrap samples "
             f"for ranks within country and from 200 bootstrap samples for ranks within group. The p-values are not adjusted. The last column is the average of {len(d)} estimates with ranks within group when the women who told someone are selected at random, with the standard error of the average in parentheses. "
             "The test of H4 already subtracts the average gain when telling is random, and the last column is, therefore, empty for H4.")
    kinds = {k: f for k in ("forest", "boosting") if (f := C.TAB / f"trees_bootstrap_{k}.csv").exists()}   # step10_trees_bootstrap.py
    if kinds:
        d = pd.read_csv(C.TAB / "placebo_draws.csv")
        t0 = t.assign(at_random=d.mean(numeric_only=True).reindex(t.index), at_random_se=(d.std(numeric_only=True) / len(d) ** 0.5).reindex(t.index))
        names = {"H1": "H1. Women who never told anyone, disclosed cases minus random cases", "H2": "H2. Change for women who never told anyone minus change for women who told someone",
                 "H3 union": "H3a. In a union compared with separated or divorced", "H3 nocash": "H3b. No paid work for cash compared with paid work",
                 "H3 nosay": "H3c. No say in household decisions compared with say",
                 "change, In a union": "Change, women in a union who never told anyone", "change, Separated or divorced": "Change, separated or divorced women who never told anyone"}
        rows = [{"Model": m, "Hypothesis": l, "Estimate": num(x.estimate[s]), "SE": num(x.se[s]), "95% CI": f"[{num(x.low[s])}, {num(x.high[s])}]", "p": pv(x.p[s]),
                 "Average, telling at random": f"{num(x.at_random[s])} ({num(x.at_random_se[s])})" if s.startswith("H") else "", "Estimate minus average": num(x.estimate[s] - x.at_random[s]) if s.startswith("H") else ""}
                for m, x in [("Elastic net", t0)] + [({"forest": "Random forest", "boosting": "Gradient-boosted trees"}[k], pd.read_csv(f, index_col=0)) for k, f in kinds.items()] for s, l in names.items()]
        save("table_S67", pd.DataFrame(rows), "Estimates of the tree models with standard errors, post hoc analysis",
             "Change is the risk rank in the disclosed-cases model minus the risk rank in the random-cases model. H3a, H3b and H3c are the coefficients of Equation 2 in the manuscript. H3a, therefore, controls for the other characteristics and differs from the change for women in a union minus the change for separated or divorced women. SE is the standard error and CI is the confidence interval, from 1,000 bootstrap samples for the elastic net and 100 bootstrap samples for the tree models. The trees are trained again in every bootstrap sample. "
             "The p-values are not adjusted. The average when telling is random treats every random selection of cases as if the selected women had told someone, with 100 selections for the elastic net and 20 selections for the tree models, "
             "and the standard error of the average is in parentheses. The estimates of the tree models average over 20 random selections of cases, and the estimates in Tables S39 and S40 average over 10 random selections.")
