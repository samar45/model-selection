"""
engine/model_registry.py
=========================
Model registry. Design principles:

DISQUALIFY only when the model is FUNDAMENTALLY WRONG:
  - arch_effects    → ARIMAX cannot model conditional variance
  - intermittent    → ARIMA/ETS/Prophet produce nonsense on sparse zeros
  - not_is_linear   → LinearRegression is wrong on non-linear data
  - is_linear       → ML tree models add no value over linear models
  - not_has_exog    → ARIMAX/SARIMAX/VARMAX require exog to even run
  - not_seasonal    → SARIMA/SARIMAX seasonal component is meaningless
  - not_intermittent→ IMD is only for sparse demand
  - not_arch        → ARIMA_GARCH makes no sense without ARCH effects

DO NOT disqualify based on series length — scoring handles that.
A short series can still be fit by any model; it just may not be the best.
min_obs handles absolute impossibility (can't fit p params with < p obs).

VARMAX: only when data has 2+ genuine target series.
        Exogenous cols are NOT multiple targets.
"""

from config import MODEL_COMPLEXITY

_PERIOD = "__period__"   # sentinel — resolved to 2*period at scoring time


MODEL_REGISTRY = {

    # ──────────────────────────────────────────────────────────────────────
    "ARIMA": {
        "description": (
            "Autoregressive Integrated Moving Average. "
            "Best for univariate, non-seasonal, autocorrelated series."
        ),
        "requires": ["autocorrelated"],
        "prefers":  [
            "stationary",
            "not_seasonal",
            "not_has_exog",
            "not_arch_effects",
            "is_linear",
        ],
        "dislikes": [
            "arch_effects",       # GARCH models this better
            "multi_seasonal",     # SARIMA/Prophet handle this better
            "series_length==short",
        ],
        "disqualify": [
            "intermittent",       # ARIMA breaks on zero-inflated data
        ],
        "min_obs": 20,
        "complexity": MODEL_COMPLEXITY["ARIMA"],
        "config_hint": {
            "order":      "({p},d,{q}) — d based on differencing needed",
            "select_via": "AIC/BIC on ACF/PACF plots",
        },
    },

    # ──────────────────────────────────────────────────────────────────────
    "SARIMA": {
        "description": (
            "Seasonal ARIMA. Best for univariate series with clear "
            "single seasonality and autocorrelation."
        ),
        "requires": ["autocorrelated", "seasonal"],
        "prefers":  [
            "stationary",
            "not_has_exog",
            "not_arch_effects",
            "not_multi_seasonal",
        ],
        "dislikes": [
            "arch_effects",
            "multi_seasonal",     # Prophet handles this better
            "series_length==short",
        ],
        "disqualify": [
            "intermittent",       # seasonal structure meaningless on sparse zeros
        ],
        "min_obs": _PERIOD,       # need at least one full seasonal cycle
        "complexity": MODEL_COMPLEXITY["SARIMA"],
        "config_hint": {
            "order":      "({p},d,{q})({P},D,{Q})[{s}]",
            "select_via": "AIC minimisation or auto_arima",
        },
    },

    # ──────────────────────────────────────────────────────────────────────
    "ARIMAX": {
        "description": (
            "ARIMA with exogenous regressors. Best when you have "
            "external predictors but no seasonality."
        ),
        "requires": ["has_exog"],   # autocorr undetectable when exog dominates variance
        "prefers":  [
            "autocorrelated",
            "stationary",
            "not_seasonal",
            "not_arch_effects",
        ],
        "dislikes": [
            "arch_effects",
            "multi_seasonal",
            "series_length==short",
        ],
        "disqualify": [
            "arch_effects",   # ARIMAX cannot model conditional variance — use ARIMA_GARCH
            "intermittent",
        ],
        "min_obs": 20,
        "complexity": MODEL_COMPLEXITY["ARIMAX"],
        "config_hint": {
            "order": "({p},d,{q})",
            "exog":  "Include all provided exogenous columns",
        },
    },

    # ──────────────────────────────────────────────────────────────────────
    "SARIMAX": {
        "description": (
            "Seasonal ARIMA with exogenous variables. "
            "Handles seasonality + external regressors simultaneously."
        ),
        "requires": ["seasonal", "has_exog"],   # autocorr undetectable when exog dominates variance
        "prefers":  [
            "autocorrelated",
            "stationary",
            "not_arch_effects",
            "not_multi_seasonal",
        ],
        "dislikes": [
            "arch_effects",
            "multi_seasonal",
            "series_length==short",
        ],
        "disqualify": [
            "intermittent",
        ],
        "min_obs": _PERIOD,
        "complexity": MODEL_COMPLEXITY["SARIMAX"],
        "config_hint": {
            "order": "({p},d,{q})({P},D,{Q})[{s}]",
            "exog":  "Include all provided exogenous columns",
        },
    },

    # ──────────────────────────────────────────────────────────────────────
    "AutoARIMA": {
        "description": (
            "Automatic ARIMA order selection. Good general-purpose baseline "
            "when the exact structure is uncertain."
        ),
        "requires": [],
        "prefers":  [
            "autocorrelated",
            "not_arch_effects",
            "not_multi_seasonal",
        ],
        "dislikes": [
            "arch_effects",
            "multi_seasonal",
            "series_length==short",
        ],
        "disqualify": [
            "intermittent",       # ARIMA-based models structurally unsuitable for sparse demand
        ],
        "min_obs": 10,
        "complexity": MODEL_COMPLEXITY["AutoARIMA"],
        "config_hint": {
            "stepwise": True,
            "seasonal": "Set to True if seasonal=True",
            "m":        "Set to seasonal period",
        },
    },

    # ──────────────────────────────────────────────────────────────────────
    "VARMAX": {
        "description": (
            "Vector ARMAX. Models multiple interdependent TARGET series jointly. "
            "Only meaningful when forecasting 2+ dependent variables simultaneously."
        ),
        "requires": ["has_multiple_targets"],   # only when 2+ genuine target series provided
        "prefers":  [
            "autocorrelated",
            "not_arch_effects",
            "has_exog",
        ],
        "dislikes": [
            "arch_effects",
            "intermittent",
            "series_length==short",
        ],
        "disqualify": [
            "intermittent",
        ],
        "min_obs": 50,
        "complexity": MODEL_COMPLEXITY["VARMAX"],
        "config_hint": {
            "order": "(p, q)",
            "note":  "Check Granger causality before including all series",
        },
    },

    # ──────────────────────────────────────────────────────────────────────
    "ETS": {
        "description": (
            "Exponential Smoothing (Error-Trend-Seasonal). "
            "Robust for trend + seasonal data. No exogenous support."
        ),
        "requires": [],
        "prefers":  [
            "trend",
            "seasonal",
            "not_arch_effects",
            "not_has_exog",
        ],
        "dislikes": [
            "arch_effects",
            "has_exog",           # ETS ignores exog — other models use them better
            "multi_seasonal",
            "series_length==short",
        ],
        "disqualify": [
            "intermittent",       # ETS level equation breaks on zeros
        ],
        "min_obs": 10,
        "complexity": MODEL_COMPLEXITY["ETS"],
        "config_hint": {
            "error":    "add or mul (try multiplicative for positive data)",
            "trend":    "add (damped if long horizon)",
            "seasonal": "add or mul",
            "period":   "Set to seasonal period",
        },
    },

    # ──────────────────────────────────────────────────────────────────────
    "Prophet": {
        "description": (
            "Facebook Prophet. Designed for business time series with "
            "strong seasonal patterns, trend changepoints, and holiday effects."
        ),
        "requires": [],
        "prefers":  [
            "trend",
            "seasonal",
            "multi_seasonal",
            "series_length==long",
            "series_length==very_long",
        ],
        "dislikes": [
            "series_length==short",
            "series_length==medium",
            "intermittent",
            "arch_effects",
        ],
        "disqualify": [
            "intermittent",       # sparse zeros break Prophet's additive decomposition
        ],
        "min_obs": 30,
        "complexity": MODEL_COMPLEXITY["Prophet"],
        "config_hint": {
            "changepoint_prior_scale": 0.05,
            "seasonality_mode":        "additive or multiplicative",
            "yearly_seasonality":      "True if M/Q/W frequency",
            "add_regressor":           "Add exogenous cols as extra regressors",
        },
    },

    # ──────────────────────────────────────────────────────────────────────
    "ARIMA_GARCH": {
        "description": (
            "ARIMA for mean equation + GARCH for variance equation. "
            "Built for financial/returns data with volatility clustering."
        ),
        "requires": ["arch_effects"],     # no point without genuine ARCH
        "prefers":  [
            "autocorrelated",
            "not_seasonal",
            "not_has_exog",
            "series_length==long",
            "series_length==very_long",
        ],
        "dislikes": [
            "intermittent",
            "seasonal",
            "series_length==short",
            "series_length==medium",
        ],
        "disqualify": [
            "intermittent",       # zero-inflation is not volatility clustering
        ],
        "min_obs": 50,
        "complexity": MODEL_COMPLEXITY["ARIMA_GARCH"],
        "config_hint": {
            "arima_order":  "({p},d,{q})",
            "garch_order":  "(1,1) — standard starting point",
            "distribution": "Normal or Student-t",
        },
    },

    # ──────────────────────────────────────────────────────────────────────
    "XGBoost": {
        "description": (
            "Gradient boosted trees for time series (with lag features). "
            "Excels on large, non-linear datasets with many external features."
        ),
        "requires": ["not_is_linear"],    # tree ensembles add no value on linear data
        "prefers":  [
            "has_exog",
            "autocorrelated",
            "series_length==long",
            "series_length==very_long",
        ],
        "dislikes": [
            "series_length==short",
            "series_length==medium",
            "is_linear",
        ],
        "disqualify": [
            "intermittent",       # trees mishandle structural zeros
        ],
        "min_obs": 50,
        "complexity": MODEL_COMPLEXITY["XGBoost"],
        "config_hint": {
            "features":      "Lag features (1..p), rolling stats, date features",
            "n_estimators":  200,
            "learning_rate": 0.05,
            "cv":            "Time-series cross-validation (TimeSeriesSplit)",
        },
    },

    # ──────────────────────────────────────────────────────────────────────
    "LightGBM": {
        "description": (
            "Light Gradient Boosting Machine. Faster than XGBoost on very large "
            "datasets, similar non-linear feature-driven approach."
        ),
        "requires": ["not_is_linear"],
        "prefers":  [
            "has_exog",
            "autocorrelated",
            "series_length==long",
            "series_length==very_long",
        ],
        "dislikes": [
            "series_length==short",
            "series_length==medium",
            "is_linear",
        ],
        "disqualify": [
            "intermittent",
        ],
        "min_obs": 50,
        "complexity": MODEL_COMPLEXITY["LightGBM"],
        "config_hint": {
            "features":      "Lag features, rolling stats, date features",
            "num_leaves":    31,
            "learning_rate": 0.05,
            "cv":            "TimeSeriesSplit",
        },
    },

    # ──────────────────────────────────────────────────────────────────────
    "RandomForest": {
        "description": (
            "Random Forest Regressor for time series (lag features). "
            "Robust, interpretable tree-based model for non-linear data."
        ),
        "requires": ["not_is_linear"],
        "prefers":  [
            "has_exog",
            "autocorrelated",
            "series_length==long",
            "series_length==very_long",
        ],
        "dislikes": [
            "series_length==short",
            "series_length==medium",
            "is_linear",
        ],
        "disqualify": [
            "intermittent",
        ],
        "min_obs": 30,
        "complexity": MODEL_COMPLEXITY["RandomForest"],
        "config_hint": {
            "features":      "Lag features, rolling mean/std, date features",
            "n_estimators":  100,
            "cv":            "TimeSeriesSplit",
        },
    },

    # ──────────────────────────────────────────────────────────────────────
    "LinearRegression": {
        "description": (
            "OLS Linear Regression with time/trend features. "
            "Only suitable when the relationship is demonstrably linear."
        ),
        "requires": ["is_linear"],
        "prefers":  [
            "trend",
            "not_seasonal",
            "not_arch_effects",
            "not_has_exog",
        ],
        "dislikes": [
            "arch_effects",
            "seasonal",
            "has_exog",           # ARIMAX handles exog with autocorr better
        ],
        "disqualify": [
            "not_is_linear",      # fundamentally wrong model on non-linear data
            "autocorrelated",     # residual autocorrelation violates OLS assumptions
            "intermittent",
        ],
        "min_obs": 10,
        "complexity": MODEL_COMPLEXITY["LinearRegression"],
        "config_hint": {
            "features": "Time index, trend polynomial, seasonal dummies if needed",
            "check":    "Verify residuals are not autocorrelated (DW test)",
        },
    },

    # ──────────────────────────────────────────────────────────────────────
    "LSTM": {
        "description": (
            "Long Short-Term Memory neural network. Best for very long, "
            "complex, non-linear sequences with deep temporal patterns."
        ),
        "requires": [],
        "prefers":  [
            "not_is_linear",
            "multi_seasonal",
            "series_length==long",
            "series_length==very_long",
        ],
        "dislikes": [
            "series_length==short",
            "series_length==medium",
            "is_linear",
            "intermittent",
        ],
        "disqualify": [],          # min_obs=500 acts as natural gate
        "min_obs": 500,
        "complexity": MODEL_COMPLEXITY["LSTM"],
        "config_hint": {
            "look_back":    "30–100 steps",
            "units":        "50–200 hidden units",
            "epochs":       100,
            "batch_size":   32,
            "validation":   "Walk-forward validation",
            "scaling":      "MinMaxScaler or StandardScaler mandatory",
        },
    },

    # ──────────────────────────────────────────────────────────────────────
    "IMD": {
        "description": (
            "Intermittent Demand Models (Croston, SBA, TSB). "
            "Specifically designed for sparse demand series with many zeros."
        ),
        "requires": ["intermittent"],
        "prefers":  [
            "series_length==medium",
            "series_length==long",
            "not_arch_effects",
        ],
        "dislikes": [
            "series_length==short",
        ],
        "disqualify": [],          # if intermittent=True, IMD can always be tried
        "min_obs": 20,
        "complexity": MODEL_COMPLEXITY["IMD"],
        "config_hint": {
            "method": "Croston (standard) → SBA (Syntetos-Boylan) for bias-correction",
            "alpha":  "0.1 - 0.3 (smoothing parameter)",
        },
    },

}