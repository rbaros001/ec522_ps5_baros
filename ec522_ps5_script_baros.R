# set working directory 
setwd("/Users/reganbaros/ec522_ps5_baros")

# load package 
library(tidyverse)
library(fpp3)
library(glmnet)
library(ranger)
library(xgboost)
library(fredr)
library(pROC)
library(knitr)

## ================== ##
## ======PART 2====== ##
## ================== ##

# 2.1 The Data 

  #  UNRATE: monthly change in the unemployment rate in percentage points 

  # Training sample (April 1960–December 1979): used to estimate the lasso and ridge regression for each candidate value of \(\lambda\).
  # Validation sample (January 1980–December 1989): used to choose \(\lambda\) (Part 2.2).
  # Test sample (January 1990–December 2019): used for the TS-CV horse race (Part 2.4), with \(\lambda\) held fixed at the values chosen on the validation sample.

fm <- read_csv("data/fredmd_transformed.csv", show_col_types = FALSE)
dim(fm)

fm_u <- fm |>
  mutate(y_next = lead(UNRATE)) |>     # next month's change in the unemployment rate
  filter(!is.na(y_next))

X <- fm_u |> select(-date, -y_next) |> as.matrix()   # predictors: all series this month
y <- fm_u$y_next                                     # target: next month's change

train <- fm_u$date < as.Date("1979-12-01")                                     # 1960-1979
val   <- fm_u$date >= as.Date("1979-12-01") & fm_u$date < as.Date("1989-12-01") # 1980-1989

X_train <- X[train, ]
y_train <- y[train]
X_val   <- X[val, ]
y_val   <- y[val]

# 2.1b Compute the mean of the target variable (next month's change in the unemployment rate) over the training sample and over the validation sample. (use y_train, y_val, and the mean() function)
mean_train <- mean(y_train)
mean_val <- mean(y_val)

  # Both means are close to zero. the mean of the validation sample is -0.005 and the mean for the training sample is 0.00253. 
  # With the validation sample being -0.005, this roughly doubles the mean of the training sample. This is important because it shows that the unemployment rate is not changing much over time, and that the model will have to be able to predict small changes in the unemployment rate.

# 2.2 Choose \(\lambda\) on a Validation Sample
  # estimate the lasso (alph = 1) and the ridge regression (alpha = 0) on the training sample for a grid of 60 values of \(\lambda\).
  # then compute the RMSE of forescasts on the validation sample for each value of \(\lambda\).

grid <- 10^seq(2, -3, length.out = 60)

fit_lasso <- glmnet(X_train, y_train, alpha = 1, lambda = grid)
fit_ridge <- glmnet(X_train, y_train, alpha = 0, lambda = grid)

validation <- bind_rows(
  tibble(method = "Lasso", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_lasso, X_val))^2))),
  tibble(method = "Ridge", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_ridge, X_val))^2))))

ggplot(validation, aes(lambda, rmse, color = method)) +
  geom_line() +
  scale_x_log10() +
  labs(title = "Validation RMSE, 1980-1989",
       x = "lambda (log scale)", y = "RMSE", color = NULL) +
  theme_minimal()

lam_lasso <- grid[which.min(validation$rmse[validation$method == "Lasso"])]
lam_ridge <- grid[which.min(validation$rmse[validation$method == "Ridge"])]
c(lasso = lam_lasso, ridge = lam_ridge)

  # The value of lambda that was chosen for the lasso regression is 0.0126 and for the ridge regression is 0.287. The lasso regression has a lower RMSE than the ridge regression, which suggests that the lasso regression is a better model for this data.
  # When lambda is small, the lasso regression has a lower RMSE than the ridge regression. However, as lambda increases, the RMSE of the lasso regression increases more rapidly than the RMSE of the ridge regression. This suggests that the lasso regression is more sensitive to changes in lambda than the ridge regression.
  # Each end of the plot forecasts poorly because the RMSE is high for both models. The lasso regression has a higher RMSE than the ridge regression, which suggests that the lasso regression is a better model for this data. However, both models have a high RMSE, which suggests that they are not good models for this data. This could be because the unemployment rate is not changing much over time, and that the model will have to be able to predict small changes in the unemployment rate.                

# 2.3 Which of the variables does the lasso select:
  # estimate the lasso on the training sample using the value of \(\lambda\) chosen on the validation sample. 
first <- fm_u$date < as.Date("1989-12-01")
b <- coef(glmnet(X[first, ], y[first], alpha = 1, lambda = grid), s = lam_lasso)

kept <- tibble(series = rownames(b), beta = b[, 1]) |>
  filter(series != "(Intercept)", beta != 0) |>
  arrange(desc(abs(beta)))

kept
nrow(kept)

  # The lasso model keeps 19 rows. The 5 series with the absolute largest parameters are: USTPU, NDMANEMP, IMPAT, HOUSTW, CUSR0000SAS
  # USTPU: All Employees: Trade, Transportation & Utilities 
  # NDMANEMP: All Employees: Non-durable goods 
  # IPMAT: IP: Materials
  # HOUSTW: Housing Starts, West
  # CUSR0000SAS: CPI : Services
  # Given the validation sample was negative, it makes sense that the five largest parameters are also negative. UNRATE itself is not among them. This makes sense because we are using the other series to predict the change in the unemployment rate, so it is not surprising that UNRATE itself is not among the largest parameters. The other series are likely to be informative about the change in the unemployment rate. Furthermore the lasso series will drop anything that is deemed unnecessary.

# 2.4 Horse Race 
  # Now run an expanding-window TS-CV with \(h = 1\) and test sample forecasts from January 1990 to December 2019. Your first training sample will be the original training sample (1960–1979) plus the validation sample (1980–1989), for a total sample of 1960–1989. Your training sample will then grow as your forecast origin moves through the test sample. The comparison models will be:
    # An AR(1) regression for the change in unemployment. This is equivalently stated as an ARIMA(1,1,0) for the levels of the unemployment rate.
    # Ridge regression with \(\lambda\) fixed at the value chosen in 2.2.
    # Lasso regression with \(\lambda\) fixed at the value chosen in 2.2.

origins <- which(fm_u$date >= as.Date("1989-12-01"))
own <- X[, "UNRATE"]           # this month's change in unemployment, for the AR(1)

e_ar <- e_ridge <- e_lasso <- n_kept <- numeric(length(origins))
for (j in seq_along(origins)) {
  T <- origins[j]
  tr <- 1:(T - 1)               # rows in this training sample
  e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
  f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
  f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
  e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam_ridge)
  e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam_lasso)
  n_kept[j] <- sum(coef(f_l, s = lam_lasso)[-1] != 0)
}

unrate_results <- tibble(
  Model = c("AR(1)", "Ridge", "Lasso"),
  RMSE = sqrt(c(mean(e_ar^2), mean(e_ridge^2), mean(e_lasso^2))),
  MAE = c(mean(abs(e_ar)), mean(abs(e_ridge)), mean(abs(e_lasso))))
unrate_results

# 2.4a: Number of forecasts in this horse race: 3.
  # The lasso model forecastes the best with the lowest RMSE and MAE. 
  # Table with forecast evaluation results:
kable(
  unrate_results,
  digits = 5,
  col.names = c("Model", "RMSE", "MAE"),
  caption = "Out-of-Sample Forecast Evaluation: Monthly Change in UNRATE"
)

# 2.4b Test whether the AR(1) and the lasso are equally accurate with a Diebold–Mariano test with squared error loss:
forecast::dm.test(e_ar, e_lasso, h = 1, power = 2)

  # The positive 3.8003 DM statistic indicates that the AR(1) model has larger errors, and therefore the lasso model is more accurate. The p-value of 0.00017 indicates that this difference is statistically significant at the 5% level. Therefore, we reject the null hypothesis that the AR(1) and lasso models are equally accurate, and conclude that the lasso model is more accurate than the AR(1).

# 2.4c Plot n_kept over fm_u$date[origins]
ggplot(tibble(date = fm_u$date[origins], n_kept = n_kept), aes(date, n_kept)) +
  geom_line() +
  labs(title = "Number of Series Kept by Lasso Over Time",
       x = "Date", y = "Number of Series Kept") +
  theme_minimal()

  # The number of series kept by the lasso model varies over time, with a general trend of decreasing number of series kept as time progresses. This suggests that the lasso model is becoming more selective in the series it keeps as more data becomes available. 

# 2.5 Sparse vs Dense: housing Starts 
penalized_race <- function(target) {
  d <- fm |> mutate(y_next = lead(.data[[target]])) |> filter(!is.na(y_next))
  X <- d |> select(-date, -y_next) |> as.matrix()
  y <- d$y_next
  own <- X[, target]
  train <- d$date < as.Date("1979-12-01")
  val   <- d$date >= as.Date("1979-12-01") & d$date < as.Date("1989-12-01")
  lam <- c(ridge = 0, lasso = 1) |>            # choose lambda on the validation sample
    map_dbl(function(a) {
      f <- glmnet(X[train, ], y[train], alpha = a, lambda = grid)
      grid[which.min(colMeans((y[val] - predict(f, X[val, ]))^2))]
    })
  origins <- which(d$date >= as.Date("1989-12-01"))
  e_ar <- e_ridge <- e_lasso <- numeric(length(origins))
  for (j in seq_along(origins)) {
    T <- origins[j]
    tr <- 1:(T - 1)
    e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
    f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
    f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
    e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam["ridge"])
    e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam["lasso"])
  }
  tibble(target,
         RMSE_AR = sqrt(mean(e_ar^2)),
         RMSE_ridge = sqrt(mean(e_ridge^2)),
         RMSE_lasso = sqrt(mean(e_lasso^2)))
}

penalized_race("UNRATE")    # should match your results in 2.4
penalized_race("HOUST")

  # HOUST enters FRED-MD as the log level of housing starts. The months value is by far the best single predictor of next months 
  # The lasso model still beats the ridge model for housing starts. Ridge does worse with the housing starts because the HOUST is enters as the log-level, and therefore the months value is the best predictor of the nest months. This mimicsa sparse proble, where only a few predictors matter. In ridge models, the estimates are best with many predictors that each matter a little bit, a dense problem. 

## ================== ##
## ======PART 3====== ##
## ================== ##

# 3.1 The Data
# 3.1a: vic_elec data are half-hourly

elec <- vic_elec |>
  index_by(Date = as_date(Time)) |>
  summarise(Peak = max(Demand) / 1e3,          # peak half-hourly demand (GW)
            Temp = max(Temperature),           # daily max temperature (C)
            Holiday = any(Holiday)) |>
  mutate(Day = wday(Date, label = TRUE),       # day of the week
         Lag1 = lag(Peak, 1),                  # yesterday's peak
         Lag7 = lag(Peak, 7),                  # peak one week ago
         TempLag1 = lag(Temp, 1)) |>           # yesterday's max temperature
  filter(!is.na(Lag7)) |>
  as_tibble()

# 3.1b. Make a scatter plot of Peak against Temp, with a title and axis labels.
ggplot(elec, aes(Temp, Peak)) +
  geom_point() +
  labs(title = "Peak Electricity Demand vs Temperature",
       x = "Temperature (C)", y = "Peak Electricity Demand (GW)") +
  theme_minimal()

  # The relationship between peak electricity demand and temperature is non-linear and the shape resembles a check mark. As temperature increases, peak electricity demand also increases, but at a decreasing rate. This is likely due to the increased use of air conditioning during hotter days, which drives up electricity demand. However, at very high temperatures, the increase in demand may level off as people may limit their use of air conditioning. There is also a high demand for electricity during colder temperatures. Looking at the scatter plot the points during colder temperatures are more dense, indicating that there is less variability in electricity demand during colder days. This also may indicate that there is a larger number of people demanding electricity during colder days.

# 3.2. Tune Boosting on a Validation Sample
features <- c("Day", "Holiday", "Temp", "Lag1", "Lag7")

fit_xgb <- function(d, depth, eta, rounds) {
  xgboost(x = d[features], y = d$Peak, nrounds = rounds, max_depth = depth,
          learning_rate = eta, nthreads = 1, seed = 422)
}

tr <- filter(elec, year(Date) == 2012)
va <- filter(elec, year(Date) == 2013)

xgb_grid <- expand_grid(depth = c(2, 4, 6), eta = c(0.05, 0.3), rounds = c(100, 500))
xgb_grid$val_rmse <- NA
for (i in 1:nrow(xgb_grid)) {
  m <- fit_xgb(tr, xgb_grid$depth[i], xgb_grid$eta[i], xgb_grid$rounds[i])
  xgb_grid$val_rmse[i] <- sqrt(mean((va$Peak - predict(m, va[features]))^2))
}
xgb_grid <- arrange(xgb_grid, val_rmse)
xgb_grid
best <- xgb_grid[1, ]

# How many combinations of tuning parameters does the code given above try? Which combination is chosen? Do deeper trees do better or worse than shallow ones?
  # The code tries a total of 12 combinations of tuning parameters. This is calculated by multiplying the number of options for each parameter: 3 depths (2, 4, 6) * 2 learning rates (0.05, 0.3) * 2 rounds (100, 500) = 12 combinations.
  # The combination that is chosen is depth = 4, eta = 0.3
  # Deeper trees (depth = 6) do worse than shallower ones (depth = 2 or 4). The best combination has a depth of 4, which suggests that a moderate depth is optimal for this dataset. Deeper trees may overfit the training data, leading to worse performance on the validation set.

# 3.3 The Horse Race 
  # TS-CV using a test sample that includes every day of 2014. The forecast horizon is \(h=1\) day ahead. The training sample is an expanding window, and to speed things up, we re-estimate the models every 28 days
    # a seasonal random walk (the peak on the same day last week)
    # a regression that is linear in temperature
    # a regression with temperature and temperature squared
    # a random forest
    # boosting with the tuning parameters chosen in 3.2
    # test_dates <- elec$Date[year(elec$Date) == 2014]
    # refit_dates <- test_dates[seq(1, length(test_dates), by = 28)]

test_dates <- elec$Date[year(elec$Date) == 2014]
refit_dates <- test_dates[seq(1, length(test_dates), by = 28)]

elec_fc <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_lin  <- lm(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train)
  m_quad <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + Lag1 + Lag7, data = train)
  m_rf   <- ranger(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train, seed = 422)
  m_xgb  <- fit_xgb(train, best$depth, best$eta, best$rounds)
  elec_fc <- bind_rows(elec_fc, tibble(
    Date = test$Date, Actual = test$Peak,
    srw = test$Lag7,
    linear = predict(m_lin, test),
    quadratic = predict(m_quad, test),
    forest = predict(m_rf, test)$predictions,
    boosting = predict(m_xgb, test[features])))
}

elec_accuracy <- function(fc) {
  fc |>
    pivot_longer(-c(Date, Actual), names_to = "Model", values_to = "Forecast") |>
    group_by(Model) |>
    summarise(RMSE = sqrt(mean((Actual - Forecast)^2)),
              MAE = mean(abs(Actual - Forecast))) |>
    arrange(RMSE)
}
elec_accuracy(elec_fc)

  # 3.3a: Table of results, compare to daily demands 
kable(
  elec_accuracy(elec_fc),
  digits = 5,
  col.names = c("Model", "RMSE", "MAE"),
  caption = "Out-of-Sample Forecast Evaluation: Daily Peak Electricity Demand"
)

  # The boosting model has the lowest RMSE and MAE, indicating that it is the most accurate model for forecasting daily peak electricity demand.
  # Compared to the total daily demand we found in class, follow similar patters for what models are best. The errors here look smaller than the total errors that were found in class. 

# 3.3b Find the largest peak in the training data (2012–2013). Then, list the days in 2014 when the peak was higher than the 2012–2013 peak:
max(elec$Peak[year(elec$Date) <= 2013])
elec_fc |> filter(Actual > max(elec$Peak[year(elec$Date) <= 2013]))
  # max 2013: 8.897 
  # For these days, compare the forecasts of the forest and boosting with the regression with temperature squared. Explain what you see using what you learned in class about how trees forecast. Why would this matter to a grid operator?
  # The forecasts the forest and the boosting models are closer to the actual values than the regression with temperature squared. We can see that the relationship is non-linear, and therefore the linear model will fall short in predicting these values every time. Trees can capture complex interactions and non-linearities in the data making them better predictors for this data set, while linear regression models are limited to linear relationships. 

# 3.4. Feature Engineering: Yesterday’s Temperature
features2 <- c(features, "TempLag1")       # add yesterday's temperature

elec_fc2 <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_quad2 <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + TempLag1 + I(TempLag1^2) +
                  Lag1 + Lag7, data = train)
  m_xgb2 <- xgboost(x = train[features2], y = train$Peak, nrounds = best$rounds,
                    max_depth = best$depth, learning_rate = best$eta,
                    nthreads = 1, seed = 422)
  elec_fc2 <- bind_rows(elec_fc2, tibble(
    Date = test$Date, Actual = test$Peak,
    quadratic_templag = predict(m_quad2, test),
    boosting_templag = predict(m_xgb2, test[features2])))
}
elec_accuracy(elec_fc2)

  # The new feature decreases the RMSE and MAE in both models. The quadratic is not the best overall fit. This tells us that it is important to consider what the data looks like and what features are influencing it. Having a "fancy" model may not accurately capture what is influencing the data, and therefore it may not produce the best results. 

## ================== ##
## ======PART 4====== ##
## ================== ##

# 4.1 The Data
ids <- c("USREC", "GS10", "TB3MS", "UNRATE")
rec_raw <- map(ids, \(id) fredr(series_id = id) |>
                 select(date, value) |>
                 rename(!!id := value)) |>
  reduce(inner_join, by = "date")
write_csv(rec_raw, "data/recession_data.csv")

rec_raw <- read_csv("data/recession_data.csv", show_col_types = FALSE)

# 4.2 The Horse Race at Horizon \(h\)
rec_race <- function(h) {
  d <- rec_raw |>
    mutate(term = GS10 - TB3MS,                    # term spread
           dunemp = UNRATE - lag(UNRATE, 3),       # 3-month change in unemployment
           rec_h = lead(USREC, h)) |>              # recession h months later
    filter(date >= as.Date("1954-01-01"),
           date <= as.Date("2024-12-01") - months(h))
  first <- which(d$date == as.Date("1979-12-01"))
  out <- NULL
  for (o in first:nrow(d)) {
    train <- d[1:(o - h), ]                        # outcomes known by month o
    m_term <- glm(rec_h ~ term, family = binomial, data = train)
    m_unemp <- glm(rec_h ~ dunemp, family = binomial, data = train)
    m_both <- glm(rec_h ~ term + dunemp, family = binomial, data = train)
    m_rf <- ranger(factor(rec_h) ~ term + dunemp, data = train,
                   probability = TRUE, num.trees = 500)
    out <- bind_rows(out, tibble(
      origin = d$date[o],
      target = d$date[o] + months(h),
      y = d$rec_h[o],
      bench = mean(train$rec_h),
      logit_term = predict(m_term, d[o, ], type = "response"),
      logit_unemp = predict(m_unemp, d[o, ], type = "response"),
      logit_both = predict(m_both, d[o, ], type = "response"),
      forest = predict(m_rf, d[o, ])$predictions[, "1"]))
  }
  out
}

set.seed(422)
rec_fc_3 <- rec_race(3)
set.seed(422)
rec_fc_12 <- rec_race(12)
saveRDS(rec_fc_3, "results/rec_fc_3.rds")
saveRDS(rec_fc_12, "results/rec_fc_12.rds")


# 4.3. Brier Scores and AUC
score <- function(fc) {
  fc |>
    pivot_longer(bench:forest, names_to = "Model", values_to = "p") |>
    group_by(Model) |>
    summarise(Brier = mean((y - p)^2),
              AUC = as.numeric(auc(y, p, quiet = TRUE)))
}
score(rec_fc_3)
score(rec_fc_12)

kable(
  score(rec_fc_3),
  digits = 5,
  col.names = c("Model", "Brier Score", "AUC"),
  caption = "Out-of-Sample Forecast Evaluation: Recession Probability, h=3"
)
kable(
  score(rec_fc_12),
  digits = 5,
  col.names = c("Model", "Brier Score", "AUC"),
  caption = "Out-of-Sample Forecast Evaluation: Recession Probability, h=12"
)

  # 4.3a: The best predictor a h=3 is the logit_unemp model which has the lowest brier score and the highest AUC. This is a logit model with the change in the unemployment rate over the last three months. When h=12, the best predictor is the logit_term model, which is a logit model with 10-year yield minus 3-month T-bill rate. It makes sense that these models will be different with different forecast horizons because one is using more recent, or short term data, and the logit_term model uses long-term data. As we see through many economic models, the log-term tends to follow a somewhat predictable pattern. In the short run, the unemployment rate is more volatile and can be influenced by many factors, making it a better predictor for short-term recessions. In the long run, the term spread is a better predictor because it reflects market expectations about future economic conditions.

  # 4.3b: The random forest model does much worse than the logit models for both horizons. This could be due to the machine learning model having trouble here because there is not enough data (recessions) for the model to learn from. 

# 4.4. A Closer Look at the Short Horizon
rec_fc_3 |>
  ggplot(aes(target)) +
  geom_area(aes(y = y), fill = "grey85") +
  geom_line(aes(y = logit_unemp), color = "#D55E00") +
  labs(title = "Probability of Recession in Three Months, Logit with Unemployment Change",
       x = "Month being forecast", y = "Probability") +
  theme_minimal()

    # The forecast does not always give warning before each recession begins and instead tends to rise once the recession has already hit. There even are dips in the probability right before the recession hits. Some potential implications to consider from this are looking at what predictors are being used and evaluating if this is the best predictor for forecasting a recession. If a policy maker were to use these findings, it would be a good idea to investigate other predictors in addition to unemployment. Furthermore, using the past mistakes and models can help inform how to adjust new models to be more accurate. 

# 4.4b: ROC curve 
roc_3 <- roc(rec_fc_3$y, rec_fc_3$logit_unemp, quiet = TRUE)
plot(roc_3, legacy.axes = TRUE)

rec_fc_3 |>
  mutate(bin = cut(logit_unemp, c(0, 0.1, 0.2, 0.4, 1))) |>
  group_by(bin) |>
  summarise(months = n(),
            avg_forecast = mean(logit_unemp),
            share_recession = mean(y))

  # The forecasts are moderately calibrated. The average forecast should closely match the actual share. From the summary, we can see that bins (0, 0.1], (0.1,0.2], and (0.4, 1] forecast too high and (0.2,0.4] forecast too low. 

# 4.4c: forecast probability of a recession in three months is above 25%. Compute the true positive rate and false positive rate of this rule:
rec_fc_3 |>
  summarise(TPR = mean(logit_unemp[y == 1] > 0.25),
            FPR = mean(logit_unemp[y == 0] > 0.25))
  # the true positive rate is 0.491 and the false positive rate is 0.0582. This means that the model correctly flags 49.1% of the three month ahead recessions, and 5.82% of the time there is a false positive. If a missed recession is more costly to the manufacturer, then they should lower their threshold. With a lower threshold then the manufacturer can change production accordingly and earlier. This however will rise the false positive rates, so there is a trade-off to consider before lowering the treshold too much.











