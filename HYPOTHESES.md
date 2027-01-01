**Hypotheses and tests**

Do AI Risk Models Miss Women Who Never Told Anyone About Sexual Violence? Evidence From 18 Surveys in Nine Asia-Pacific Countries

I wrote the research questions (RQs) and hypotheses (Hs) on 23 December 2026, before opening any data file of the Demographic and Health Surveys (DHS). I made the hypotheses and the Python code public before downloading the survey files. The date of every later change to the hypotheses or the code is in the history of the repository.

**Terms**

- A disclosed case is a woman who experienced sexual violence and told someone, who can be a relative, a friend or a service.
- A woman never told anyone if she had neither sought help nor spoken to anyone about the violence.
- The disclosed-cases model learns only from the women who told someone, and counts the women who never told anyone as women without sexual violence.
- The random-cases model learns from the same number of cases, selected at random from all women who experienced sexual violence.
- The all-cases model learns from every woman who experienced sexual violence.
- The corrected model learns from the survey answers of a random 40% of women and from the disclosed cases among the other women. Every disclosed case among the other women receives a weight of 1 divided by the estimated probability of telling someone.
- The risk rank is the position of a woman from 0 (lowest predicted risk) to 100 (highest predicted risk) among the women in her country.

**Research questions and hypotheses**

RQ1 asks whether women who never told anyone receive a lower risk rank from a model trained on disclosed cases than from a model trained on the same number of cases selected at random.

- H1 states that among women who experienced sexual violence and never told anyone, the average risk rank is lower in the disclosed-cases model than in the random-cases model.
- H2 states that the change in risk rank between the random-cases model and the disclosed-cases model is more negative for women who never told anyone than for women who told someone.

RQ2 asks which women who never told anyone lose most in risk rank when a model learns from disclosed cases.

- H3a states that the loss in risk rank is larger for women in a union, who are married or live with a partner, than for separated or divorced women.
- H3b states that the loss in risk rank is larger for women without paid work for cash than for women with paid work for cash.
- H3c states that among women in a union, the loss in risk rank is larger for women with no say in household decisions than for women with a say in at least one household decision.

RQ3 asks whether a correction based on survey answers from a share of women increases the risk rank of women who never told anyone.

- H4 states that among women who never told anyone, the correction increases the average risk rank by more than the same correction increases the average risk rank when the women who told someone are selected at random.

**Tests**

- H1 is tested with the average risk rank in the disclosed-cases model minus the average risk rank in the random-cases model among women who never told anyone. A negative estimate supports H1.
- H2 is tested with the same difference among women who never told anyone minus the difference among women who told someone. A negative estimate supports H2.
- H3a, H3b and H3c are tested with one weighted linear regression among women who never told anyone. The outcome is the risk rank in the disclosed-cases model minus the risk rank in the random-cases model. The regression includes being in a union, no paid work for cash, no say in household decisions, years of schooling, household wealth, being widowed, being never married, and an indicator for every survey. Separated or divorced women are the comparison group for marital status. A negative coefficient supports H3a, H3b or H3c.
- H4 is tested with the gain in average risk rank from the correction minus the average gain when the women who told someone are selected at random. A positive estimate supports H4.
- I conclude that the correction helps women who never told anyone only if H4 is supported and the 95% confidence interval of the gain is above zero.
- Standard errors come from 1,000 bootstrap samples of primary sampling units within the strata of every survey. The p-values of the six tests are adjusted with the Holm (1979) method. A result is statistically significant if the adjusted p-value is below .05.
- Every country has the same total weight, and every survey has the same total weight within a country.

**Characteristics in the risk models**

The models learn from 22 characteristics recorded outside the violence questions. The characteristics of the woman are age, years of schooling, ability to read, household wealth, urban or rural residence, marital status, age at first union, number of children, pregnancy, work, say in household decisions, and agreement that a husband may beat his wife. The models also include reading newspapers, listening to the radio, watching television, and four barriers to health care, which are permission, money, distance and going alone. The characteristics of the partner are the age difference between the partners, his schooling and his work.

**Sensitivity checks**

Every check repeats the models with one part of the design changed. The standard errors of the checks come from a new bootstrap, which trains every logistic regression again. The random forests and the gradient-boosted trees are trained only once, and I report no p-value for the trees. The checks do not decide whether a hypothesis is supported.

- Women who experienced only sexual violence, without physical violence
- Sexual violence by a husband or partner only, with all questions of a survey and with the two questions asked in all 18 surveys
- Only women who told a formal source as disclosed cases, in all countries and in India alone
- The latest survey of every country, India alone, and all countries without India
- Weights by the number of women aged 15 to 49 in a country
- Women who never told anyone excluded from training
- Three more characteristics, which are the partner’s alcohol use, the partner’s controlling behaviour and violence by the woman’s father against her mother
- Models without marital status
- Models trained on eight countries and tested in the ninth country
- Surveys of 10% and 20% of women for the correction, and five other corrections
- Random selection of cases within women with sexual violence only and within women with physical and sexual violence
- A penalty 10 times smaller and a penalty 10 times larger
- Random forests and gradient-boosted trees instead of logistic regression with an elastic net penalty

**What I knew before opening the data**

- I had read DHS tables on telling someone by type of violence, marital status, paid work, schooling and household wealth for the same surveys. H3a and H3b are based on the DHS tables.
- I had seen no figure on telling someone by say in household decisions and no figure on the correction.
- I tested the Python code on simulated women only. The sample sizes and the percentages of women who told someone in the simulated data follow the DHS tables.

**Change to the test of H4**

I changed the test of H4 on 23 December 2026, before opening any DHS data file. The first version of the test asked whether the gain in risk rank from the correction is above zero. The new version asks whether the gain is above the average gain when the women who told someone are selected at random, because a correction that learns from additional survey answers can change the risk rank even without label bias.

**Changes to the Python code after opening the data files**

I opened the data files of 17 surveys on 31 December 2026. The data file of Papua New Guinea 2016–18 was still pending at the DHS Program and arrived later on 31 December 2026. I had tested no hypothesis and fitted no model when I made the changes below. The hypotheses and the tests are unchanged.

- In the India 2005–06 file, the variable for the primary sampling unit (V021) is empty. The code reads the cluster number (V001) instead.
- 26 women with sexual violence, 25 in the Philippines 2017 and one in Afghanistan 2015, answered that they had sought help, but the files do not record from whom. The code now counts the 26 women as women who told someone.
- In the Philippines 2008 file, the answers on fighting back are stored in S1133A and S1133B. Fighting back does not count as telling someone. 198 women with sexual violence only fought back and were not asked whether they had told anyone, so the code excludes the 198 women.
- The code that compares the data files with the DHS tables now also applies the DHS definitions, which count forced first intercourse as sexual violence in Nepal 2011, the Philippines 2008 and Timor-Leste 2009–10. The definition of sexual violence in the study is unchanged and excludes forced first intercourse.
- A test on simulated women showed that the faster model fits in the bootstrap samples used the standard deviations of the characteristics in the full sample, while a complete fit calculates the standard deviations again in every bootstrap sample. The largest difference in an average risk rank was 0.097 points, above the limit of 0.05 points in the test, for widowed women. The code now calculates the standard deviations again in every bootstrap sample, and the largest difference is 0.005 points. The calculations of statistical power used the earlier version of the code.
