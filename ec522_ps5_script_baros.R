# set working directory 
setwd("/Users/reganbaros/ec522_ps5_baros/data")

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

fm <- read_csv("fredmd_transformed.csv", show_col_types = FALSE)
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












