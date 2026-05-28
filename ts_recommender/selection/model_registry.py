"""
Declarative model registry.

Rules per model
---------------
  requires   : conditions that MUST hold — any miss → disqualified
  prefers    : conditions scorer rewards/penalises softly
  dislikes   : conditions that attract a soft penalty
  disqualify : conditions that ALWAYS disqualify regardless of score
  min_obs    : absolute minimum observations needed to fit the model

Design principle: disqualify only when the model is FUNDAMENTALLY WRONG
for the data type (e.g., ARIMA on intermittent demand). Never disqualify
on series length alone — min_obs handles the hard lower bound.
"""
from ..config import MODEL_COMPLEXITY

_PERIOD = "__period__"   # sentinel resolved to 2×period at scoring time


MODEL_REGISTRY = {

    "ARIMA": {
        "description": (
            "Autoregressive Integrated Moving Average. "
            "Best for univariate, non-seasonal, autocorrelated series."
        ),
        "requires":    ["autocorrelated"],
        "prefers":     ["stationary", "not_seasonal", "not_has_exog",
                        "not_arch_effects", "is_linear"],
        "dislikes":    ["arch_effects", "multi_seasonal", "series_length==short"],
        "disqualify":  ["intermittent"],
        "min_obs":     20,
        "complexity":  MODEL_COMPLEXITY["ARIMA"],
        "config_hint": {
            "order":      "({p},d,{q}) — d based on differencing needed",
            "select_via": "AIC/BIC on ACF/PACF plots",
        },
    },

    "AutoARIMA": {
        "description": (
            "Automated ARIMA with order selection via AIC/BIC. "
            "Reliable default for autocorrelated univariate series."
        ),
        "requires":    ["autocorrelated"],
        "prefers":     ["not_has_exog", "not_arch_effects", "is_linear"],
        "dislikes":    ["multi_seasonal"],
        "disqualify":  ["intermittent"],
        "min_obs":     20,
        "complexity":  MODEL_COMPLEXITY["AutoARIMA"],
        "config_hint": {
            "order":      "auto-selected — set stepwise=True for speed",
            "select_via": "AIC/BIC grid search",
        },
    },

    "SARIMA": {
        "description": (
            "Seasonal ARIMA. Handles autocorrelation + a single seasonal period."
        ),
        "requires":    ["autocorrelated", "seasonal"],
        "prefers":     ["stationary", "not_has_exog", "not_arch_effects"],
        "dislikes":    ["multi_seasonal", "arch_effects"],
        "disqualify":  ["not_seasonal", "intermittent"],
        "min_obs":     _PERIOD,
        "complexity":  MODEL_COMPLEXITY["SARIMA"],
        "config_hint": {
            "order":          "({p},d,{q})({P},D,{Q})[s]",
            "seasonal_period": "s = inferred from frequency",
        },
    },

    "ARIMAX": {
        "description": (
            "ARIMA with exogenous regressors. "
            "Use when external drivers are known and predictable."
        ),
        "requires":    ["autocorrelated", "has_exog"],
        "prefers":     ["stationary", "not_seasonal", "is_linear"],
        "dislikes":    ["arch_effects", "multi_seasonal"],
        "disqualify":  ["not_has_exog", "intermittent", "arch_effects"],
        "min_obs":     30,
        "complexity":  MODEL_COMPLEXITY["ARIMAX"],
        "config_hint": {
            "order":      "({p},d,{q}) + exog matrix X",
            "select_via": "AIC/BIC",
        },
    },

    "SARIMAX": {
        "description": (
            "Seasonal ARIMA with exogenous regressors. "
            "Ideal for seasonal demand with known external drivers."
        ),
        "requires":    ["seasonal", "has_exog"],
        "prefers":     ["autocorrelated", "trend", "is_linear"],
        "dislikes":    ["arch_effects", "multi_seasonal"],
        "disqualify":  ["not_seasonal", "not_has_exog", "intermittent", "arch_effects"],
        "min_obs":     _PERIOD,
        "complexity":  MODEL_COMPLEXITY["SARIMAX"],
        "config_hint": {
            "order":           "({p},d,{q})({P},D,{Q})[s] + exog",
            "seasonal_period": "s = inferred from frequency",
        },
    },

    "VARMAX": {
        "description": (
            "Vector ARMAX for genuinely multivariate targets. "
            "Requires 2+ endogenous series, not just exogenous covariates."
        ),
        "requires":    ["is_multivariate", "has_exog", "autocorrelated"],
        "prefers":     ["seasonal", "stationary"],
        "dislikes":    ["arch_effects"],
        "disqualify":  ["not_has_exog", "intermittent"],
        "min_obs":     50,
        "complexity":  MODEL_COMPLEXITY["VARMAX"],
        "config_hint": {
            "order":  "({p},d,{q}) per variable",
            "note":   "ensure all series are jointly stationary",
        },
    },

    "ETS": {
        "description": (
            "Exponential Smoothing (Error-Trend-Seasonality). "
            "Best for smooth series with clear trend/seasonality but low autocorrelation."
        ),
        "requires":    [],
        "prefers":     ["seasonal", "trend", "not_arch_effects",
                        "not_has_exog", "normal_residuals"],
        "dislikes":    ["arch_effects", "multi_seasonal", "autocorrelated"],
        "disqualify":  ["intermittent", "arch_effects"],
        "min_obs":     10,
        "complexity":  MODEL_COMPLEXITY["ETS"],
        "config_hint": {
            "model":   "auto or (A,A,A) for additive trend+seasonality",
            "damped":  "True if trend weakens over time",
        },
    },

    "Prophet": {
        "description": (
            "Facebook Prophet for multi-seasonal series with trend changes. "
            "Excellent for daily data with weekly + yearly cycles."
        ),
        "requires":    ["seasonal"],
        "prefers":     ["trend", "multi_seasonal", "not_arch_effects"],
        "dislikes":    ["arch_effects", "not_seasonal"],
        "disqualify":  ["intermittent", "not_seasonal"],
        "min_obs":     _PERIOD,
        "complexity":  MODEL_COMPLEXITY["Prophet"],
        "config_hint": {
            "seasonality_mode": "additive or multiplicative",
            "changepoint_prior": "0.05–0.5 (higher = more flexible trend)",
        },
    },

    "ARIMA_GARCH": {
        "description": (
            "ARIMA mean equation + GARCH(1,1) volatility. "
            "Required for financial returns with volatility clustering."
        ),
        "requires":    ["arch_effects", "autocorrelated"],
        "prefers":     ["not_seasonal", "not_intermittent", "not_has_exog"],
        "dislikes":    ["seasonal", "multi_seasonal"],
        "disqualify":  ["not_arch_effects", "intermittent"],
        "min_obs":     100,
        "complexity":  MODEL_COMPLEXITY["ARIMA_GARCH"],
        "config_hint": {
            "mean_order":     "ARIMA({p},d,{q})",
            "variance_order": "GARCH(1,1) — standard starting point",
        },
    },

    "XGBoost": {
        "description": (
            "Gradient-boosted trees with lag features. "
            "Powerful for non-linear series with enough history."
        ),
        "requires":    [],
        "prefers":     ["not_is_linear", "series_length==long",
                        "series_length==very_long", "has_exog"],
        "dislikes":    ["is_linear", "series_length==short", "series_length==medium"],
        "disqualify":  ["intermittent", "is_linear"],
        "min_obs":     50,
        "complexity":  MODEL_COMPLEXITY["XGBoost"],
        "config_hint": {
            "lag_features":     "create lags 1..p as features",
            "n_estimators":     "100–500 with early stopping",
            "max_depth":        "3–6",
        },
    },

    "LightGBM": {
        "description": (
            "Fast gradient-boosted trees. Same profile as XGBoost, "
            "faster on large datasets."
        ),
        "requires":    [],
        "prefers":     ["not_is_linear", "series_length==long",
                        "series_length==very_long", "has_exog"],
        "dislikes":    ["is_linear", "series_length==short", "series_length==medium"],
        "disqualify":  ["intermittent", "is_linear"],
        "min_obs":     50,
        "complexity":  MODEL_COMPLEXITY["LightGBM"],
        "config_hint": {
            "lag_features": "create lags 1..p as features",
            "num_leaves":   "31–127",
            "learning_rate": "0.05–0.1",
        },
    },

    "RandomForest": {
        "description": (
            "Random forest regressor with lag features. "
            "More stable but less accurate than boosting on most TS tasks."
        ),
        "requires":    [],
        "prefers":     ["not_is_linear", "series_length==long",
                        "series_length==very_long"],
        "dislikes":    ["is_linear", "series_length==short"],
        "disqualify":  ["intermittent", "is_linear"],
        "min_obs":     50,
        "complexity":  MODEL_COMPLEXITY["RandomForest"],
        "config_hint": {
            "lag_features":  "create lags 1..p as features",
            "n_estimators":  "100–300",
        },
    },

    "LinearRegression": {
        "description": (
            "OLS with trend/seasonal dummies. "
            "Transparent baseline for short, linear series."
        ),
        "requires":    ["is_linear"],
        "prefers":     ["trend", "not_arch_effects", "normal_residuals",
                        "series_length==short"],
        "dislikes":    ["arch_effects", "multi_seasonal"],
        "disqualify":  ["not_is_linear", "intermittent"],
        "min_obs":     10,
        "complexity":  MODEL_COMPLEXITY["LinearRegression"],
        "config_hint": {
            "features": "time index, seasonal dummies, lag(1)",
            "note":     "check residual autocorrelation — use GLS if needed",
        },
    },

    "IMD": {
        "description": (
            "Intermittent Demand Models (Croston / SBA / TSB). "
            "Only meaningful for sparse series with many zeros."
        ),
        "requires":    ["intermittent"],
        "prefers":     ["not_seasonal", "not_arch_effects"],
        "dislikes":    ["seasonal", "arch_effects"],
        "disqualify":  ["not_intermittent"],
        "min_obs":     10,
        "complexity":  MODEL_COMPLEXITY["IMD"],
        "config_hint": {
            "method":  "Croston (classic) or SBA (bias-adjusted)",
            "alpha":   "smoothing parameter 0.1–0.3",
        },
    },

    "LSTM": {
        "description": (
            "Long Short-Term Memory RNN. "
            "High data appetite; best for non-linear patterns in very long series."
        ),
        "requires":    [],
        "prefers":     ["not_is_linear", "series_length==very_long",
                        "multi_seasonal", "has_exog"],
        "dislikes":    ["is_linear", "series_length==short",
                        "series_length==medium", "series_length==long"],
        "disqualify":  ["intermittent", "series_length==short", "series_length==medium"],
        "min_obs":     200,
        "complexity":  MODEL_COMPLEXITY["LSTM"],
        "config_hint": {
            "units":      "64–256 hidden units",
            "seq_len":    "2–3× seasonal period",
            "epochs":     "50–200 with early stopping",
        },
    },
}
