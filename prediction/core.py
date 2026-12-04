"""Request output-length prediction, portable artifacts and logical KV estimates.

No scheduler or server state is owned here. Predictions describe one complete
request sequence; they are neither incremental allocations nor RSS estimates.
Only offline-tree training imports scikit-learn. All inference uses stdlib.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
from typing import Protocol


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


@dataclass(frozen=True)
class RequestFeatures:
    request_id: str
    context_id: str
    prompt_tokens: int
    max_output_tokens: int
    step: int = 0
    response_class: str = "unknown"
    previous_output_tokens: int | None = None
    model_id: str = "local"
    target_words: tuple[int, int] | None = None
    context_class: str = "unknown"

    def __post_init__(self):
        for name in ("request_id", "context_id", "response_class", "model_id"):
            _text(getattr(self, name), name)
        if self.context_class not in ("short", "long", "unknown"):
            raise ValueError("context_class must be short, long, or unknown")
        _integer(self.prompt_tokens, "prompt_tokens")
        _integer(self.max_output_tokens, "max_output_tokens", 1)
        _integer(self.step, "step")
        if self.previous_output_tokens is not None:
            _integer(self.previous_output_tokens, "previous_output_tokens")
        if self.target_words is not None:
            if not isinstance(self.target_words, (tuple, list)) or len(self.target_words) != 2:
                raise ValueError("target_words must have two integer bounds")
            low, high = self.target_words
            _integer(low, "target_words lower bound")
            _integer(high, "target_words upper bound")
            if low > high:
                raise ValueError("target_words bounds are reversed")
            object.__setattr__(self, "target_words", (low, high))

    @property
    def profile(self):
        """Original document class plus requested response class, never prompt size."""
        if self.context_class not in ("short", "long") or self.response_class not in ("short", "long"):
            return "unknown"
        return ("S" if self.context_class == "short" else "L") + ("S" if self.response_class == "short" else "L")


@dataclass(frozen=True)
class Prediction:
    request_id: str
    estimated_output_tokens: int
    upper_output_tokens: int | None
    method: str
    model_version: str
    state_version: int = 0
    fallback_reason: str | None = None
    calibration_scope: str | None = None

    def __post_init__(self):
        for name in ("request_id", "method", "model_version"):
            _text(getattr(self, name), name)
        _integer(self.estimated_output_tokens, "estimated_output_tokens")
        _integer(self.state_version, "state_version")
        if self.upper_output_tokens is not None:
            _integer(self.upper_output_tokens, "upper_output_tokens")
            if self.upper_output_tokens < self.estimated_output_tokens:
                raise ValueError("upper_output_tokens cannot be below the point estimate")


@dataclass(frozen=True)
class Observation:
    request_id: str
    status: str
    actual_output_tokens: int | None
    finish_reason: str | None = None

    def __post_init__(self):
        _text(self.request_id, "request_id")
        _text(self.status, "status")
        if self.actual_output_tokens is not None:
            _integer(self.actual_output_tokens, "actual_output_tokens")


class Predictor(Protocol):
    def predict(self, features: RequestFeatures) -> Prediction: ...
    def observe(self, features: RequestFeatures, observation: Observation) -> None: ...


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _group_key(scope, *parts):
    return json.dumps([scope, *parts], separators=(",", ":"))


def _profile_groups(features, *, response_step=True):
    """Most specific first; global is usable even before finer groups are warm."""
    groups = []
    if features.profile != "unknown":
        groups.extend((("profile_step", _group_key("profile_step", features.profile, features.step)),
                       ("profile", _group_key("profile", features.profile))))
    if features.response_class in ("short", "long"):
        if response_step:
            groups.append(("response_step", _group_key("response_step", features.response_class, features.step)))
        groups.append(("response", _group_key("response", features.response_class)))
    return [*groups, ("global", _group_key("global"))]


def _scope_label(key):
    return ":".join(str(part) for part in json.loads(key))


class _BasePredictor:
    method = "base"

    def __init__(self, *, model_ids=None, grouping="baseline", min_group_samples=3):
        if grouping not in ("baseline", "profile"):
            raise ValueError("grouping must be baseline or profile")
        _integer(min_group_samples, "min_group_samples", 1)
        self.grouping, self.min_group_samples = grouping, min_group_samples
        self._legacy_state = False
        self.model_ids = sorted(set(model_ids or []))
        self.state_version = 0
        self.calibration = None
        self.provenance = {}

    @property
    def model_version(self):
        return f"{self.method}-" + _digest(self.to_dict())[:16]

    def _compatible(self, features):
        return not self.model_ids or features.model_id in self.model_ids

    def _prediction(self, features, value, fallback=None):
        _finite(value, "prediction")
        point = min(features.max_output_tokens, max(0, math.ceil(value)))
        calibration_scope = None
        if fallback in ("untrained_max_tokens", "model_mismatch_max_tokens", "unseen_group_max_tokens"):
            upper = features.max_output_tokens
        elif self.calibration is None:
            upper = None
        else:
            margin = self.calibration["residual_margin_tokens"]
            calibration_scope = "global"
            if self.grouping == "profile":
                margins = self.calibration.get("groups", {})
                for scope, key in _profile_groups(features, response_step=False):
                    group = margins.get(key)
                    if group and group["n"] >= (1 if scope == "global" else self.min_group_samples):
                        margin = group["residual_margin_tokens"]
                        calibration_scope = _scope_label(key)
                        break
            upper = min(features.max_output_tokens, max(point, math.ceil(point + margin)))
        return Prediction(features.request_id, point, upper, self.method,
                          self.model_version, self.state_version, fallback, calibration_scope)

    def _grouping_state(self):
        if self._legacy_state:
            return {}
        return dict(grouping=self.grouping, min_group_samples=self.min_group_samples)

    def observe(self, features, observation):
        if observation.request_id != features.request_id:
            raise ValueError("observation request_id does not match features")
        if observation.actual_output_tokens is not None and observation.actual_output_tokens > features.max_output_tokens:
            raise ValueError("observed output exceeds request max_output_tokens")

    def to_dict(self):
        return dict(schema_version=1, method=self.method, model_ids=self.model_ids,
                    state_version=self.state_version, calibration=self.calibration,
                    provenance=self.provenance, state=self._state())


class MaxTokensPredictor(_BasePredictor):
    """Conservative output-cap baseline; it does not certify server admission."""
    method = "max_tokens"

    def predict(self, features):
        return Prediction(features.request_id, features.max_output_tokens,
                          features.max_output_tokens, self.method, self.model_version)

    def _state(self):
        return self._grouping_state()


class LinearPredictor(_BasePredictor):
    """OLS on full prompt length, optionally fitted per profile/step hierarchy."""
    method = "linear"

    def __init__(self, slope=0.0, intercept=None, *, model_ids=None, grouping="baseline",
                 min_group_samples=3, group_models=None):
        super().__init__(model_ids=model_ids, grouping=grouping, min_group_samples=min_group_samples)
        _finite(slope, "slope")
        if intercept is not None:
            _finite(intercept, "intercept")
        self.slope, self.intercept = float(slope), intercept
        self.group_models = deepcopy(group_models or {})
        for model in self.group_models.values():
            _finite(model["slope"], "group slope")
            _finite(model["intercept"], "group intercept")
            _integer(model["n"], "group sample count", 1)

    def predict(self, features):
        if not self._compatible(features):
            return self._prediction(features, features.max_output_tokens, "model_mismatch_max_tokens")
        if self.intercept is None:
            return self._prediction(features, features.max_output_tokens, "untrained_max_tokens")
        if self.grouping == "profile":
            for scope, key in _profile_groups(features):
                model = self.group_models.get(key)
                if model and model["n"] >= (1 if scope == "global" else self.min_group_samples):
                    fallback = None if scope == "profile_step" else f"profile_fallback_{scope}"
                    return self._prediction(features, model["slope"]*features.prompt_tokens+model["intercept"], fallback)
            return self._prediction(features, self.slope*features.prompt_tokens+self.intercept, "profile_fallback_global")
        return self._prediction(features, self.slope * features.prompt_tokens + self.intercept)

    def _state(self):
        state = dict(slope=self.slope, intercept=self.intercept, **self._grouping_state())
        if not self._legacy_state:
            state["group_models"] = self.group_models
        return state


def _group(features):
    return json.dumps([features.response_class, features.step], separators=(",", ":"))


class EMAPredictor(_BasePredictor):
    """Causal EMA: response/step baseline or minimum-support profile hierarchy."""
    method = "ema"

    def __init__(self, alpha=0.3, *, groups=None, global_mean=None, model_ids=None,
                 grouping="baseline", min_group_samples=3, counts=None):
        super().__init__(model_ids=model_ids, grouping=grouping, min_group_samples=min_group_samples)
        _finite(alpha, "alpha")
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if global_mean is not None:
            _finite(global_mean, "global_mean")
            if global_mean < 0:
                raise ValueError("global_mean must be nonnegative")
        self.alpha, self.global_mean = float(alpha), global_mean
        self.groups = dict(groups or {})
        self.counts = dict(counts or {})
        for count in self.counts.values():
            _integer(count, "EMA group count")
        for key, value in self.groups.items():
            if not isinstance(key, str):
                raise ValueError("EMA group keys must be strings")
            _finite(value, "EMA group mean")
            if value < 0:
                raise ValueError("EMA group means must be nonnegative")
        self._observed = set()

    def predict(self, features):
        if not self._compatible(features):
            return self._prediction(features, features.max_output_tokens, "model_mismatch_max_tokens")
        if self.grouping == "profile":
            for scope, key in _profile_groups(features):
                value = self.groups.get(key)
                if value is not None and self.counts.get(key, 0) >= (1 if scope == "global" else self.min_group_samples):
                    fallback = None if scope == "profile_step" else f"profile_fallback_{scope}"
                    return self._prediction(features, value, fallback)
            if self.global_mean is not None:
                return self._prediction(features, self.global_mean, "profile_fallback_global")
            return self._prediction(features, features.max_output_tokens, "unseen_group_max_tokens")
        value = self.groups.get(_group(features))
        if value is not None:
            return self._prediction(features, value)
        if self.global_mean is not None:
            return self._prediction(features, self.global_mean, "unseen_group_global_mean")
        return self._prediction(features, features.max_output_tokens, "unseen_group_max_tokens")

    def observe(self, features, observation):
        super().observe(features, observation)
        # Missing/error outputs are not zero-length labels. A returned, capped
        # completion is valid for prediction of execution under that same cap.
        if observation.status != "ok" or observation.actual_output_tokens is None or not self._compatible(features):
            return
        if features.request_id in self._observed:
            raise ValueError("request already observed by EMA")
        if not self.model_ids:
            self.model_ids = [features.model_id]
        self._observed.add(features.request_id)
        value = observation.actual_output_tokens
        keys = [key for _, key in _profile_groups(features)] if self.grouping == "profile" else [_group(features)]
        for key in keys:
            old = self.groups.get(key)
            self.groups[key] = value if old is None else (1-self.alpha)*old + self.alpha*value
            self.counts[key] = self.counts.get(key, 0)+1
        self.global_mean = value if self.global_mean is None else (1-self.alpha)*self.global_mean + self.alpha*value
        self.state_version += 1

    def _state(self):
        state = dict(alpha=self.alpha, groups=self.groups, global_mean=self.global_mean,
                     observed_request_ids=sorted(self._observed), **self._grouping_state())
        if not self._legacy_state:
            state["counts"] = self.counts
        return state


OFFLINE_FEATURES = ("prompt_tokens", "max_output_tokens", "step", "previous_output_tokens",
                    "has_previous_output", "response_short", "response_long",
                    "target_words_low", "target_words_high", "has_target_words")
PROFILE_OFFLINE_FEATURES = (*OFFLINE_FEATURES, "context_short", "context_long",
                            "profile_SS", "profile_SL", "profile_LS", "profile_LL")


def _vector(features, feature_names=OFFLINE_FEATURES):
    words = features.target_words or (0, 0)
    values = [features.prompt_tokens, features.max_output_tokens, features.step,
            features.previous_output_tokens or 0, int(features.previous_output_tokens is not None),
            int(features.response_class == "short"), int(features.response_class == "long"),
            words[0], words[1], int(features.target_words is not None)]
    if tuple(feature_names) == PROFILE_OFFLINE_FEATURES:
        values.extend((int(features.context_class == "short"), int(features.context_class == "long")))
        values.extend(int(features.profile == profile) for profile in ("SS", "SL", "LS", "LL"))
    elif tuple(feature_names) != OFFLINE_FEATURES:
        raise ValueError("unsupported offline feature schema")
    return values


class OfflinePredictor(_BasePredictor):
    """Small tree with baseline or profile features; portable JSON inference."""
    method = "offline"

    def __init__(self, tree=None, *, model_ids=None, grouping="baseline", min_group_samples=3):
        super().__init__(model_ids=model_ids, grouping=grouping, min_group_samples=min_group_samples)
        self.tree = deepcopy(tree)
        if tree is not None:
            self._validate_tree()

    def _validate_tree(self):
        tree = self.tree
        if not isinstance(tree, dict) or tree.get("feature_names") not in (list(OFFLINE_FEATURES), list(PROFILE_OFFLINE_FEATURES)):
            raise ValueError("unsupported offline feature schema")
        names = ("children_left", "children_right", "feature", "threshold", "value")
        if any(not isinstance(tree.get(k), list) for k in names):
            raise ValueError("invalid offline node arrays")
        n = len(tree["value"])
        if not n or any(len(tree[k]) != n for k in names):
            raise ValueError("offline node arrays must have equal nonzero length")
        visited = set()
        def visit(i):
            if type(i) is not int or i < 0 or i >= n or i in visited:
                raise ValueError("invalid or cyclic offline tree")
            visited.add(i)
            _finite(tree["value"][i], "tree leaf value")
            _finite(tree["threshold"][i], "tree threshold")
            left, right = tree["children_left"][i], tree["children_right"][i]
            if left == right == -1:
                return
            feature = tree["feature"][i]
            if type(feature) is not int or not 0 <= feature < len(tree["feature_names"]):
                raise ValueError("invalid offline split feature")
            visit(left); visit(right)
        visit(0)
        if len(visited) != n:
            raise ValueError("offline tree contains unreachable nodes")

    def predict(self, features):
        if not self._compatible(features):
            return self._prediction(features, features.max_output_tokens, "model_mismatch_max_tokens")
        if self.tree is None:
            return self._prediction(features, features.max_output_tokens, "untrained_max_tokens")
        x, node, tree = _vector(features, self.tree["feature_names"]), 0, self.tree
        while tree["children_left"][node] != -1:
            direction = "children_left" if x[tree["feature"][node]] <= tree["threshold"][node] else "children_right"
            node = tree[direction][node]
        return self._prediction(features, tree["value"][node])

    def _state(self):
        return dict(tree=self.tree, **self._grouping_state())


def _labelled(rows):
    labelled = []
    for row in rows:
        if (row.get("test") or row.get("fake") or row.get("prompt_count_matches") is False
                or row.get("features") is None or row.get("status", "ok") != "ok"
                or row.get("actual_output_tokens") is None):
            continue
        features = RequestFeatures(**row["features"])
        value = row["actual_output_tokens"]
        _integer(value, "training output")
        if value > features.max_output_tokens:
            raise ValueError("training output exceeds max_output_tokens")
        labelled.append((features, value, row.get("finish_reason")))
    return labelled


def _ols(labelled):
    xs, ys = [f.prompt_tokens for f, _, _ in labelled], [y for _, y, _ in labelled]
    mx, my = sum(xs)/len(xs), sum(ys)/len(ys)
    denominator = sum((x-mx)**2 for x in xs)
    slope = sum((x-mx)*(y-my) for x, y in zip(xs, ys))/denominator if denominator else 0.
    return dict(slope=slope, intercept=my-slope*mx, n=len(labelled))


def fit_predictor(method, rows, alpha=0.3, *, grouping="profile", min_group_samples=3,
                  max_depth=4, min_samples_leaf=2):
    """Fit on training rows only; grouping/splits and provenance belong to pipeline."""
    predictor = create_predictor(method, alpha=alpha, grouping=grouping, min_group_samples=min_group_samples)
    labelled = _labelled(rows)
    if not labelled:
        raise ValueError("no valid real returned outputs for training")
    predictor.model_ids = sorted({f.model_id for f, _, _ in labelled})
    if method == "linear":
        fitted = _ols(labelled)
        predictor.slope, predictor.intercept = fitted["slope"], fitted["intercept"]
        if grouping == "profile":
            groups = {}
            for sample in labelled:
                for _, key in _profile_groups(sample[0]):
                    groups.setdefault(key, []).append(sample)
            predictor.group_models = {key: _ols(samples) for key, samples in groups.items()}
    elif method == "ema":
        # A group mean from training is a deterministic warm start; subsequent
        # observations in deployment update only after their completion.
        groups = {}
        for f, y, _ in labelled:
            keys = [key for _, key in _profile_groups(f)] if grouping == "profile" else [_group(f)]
            for key in keys:
                groups.setdefault(key, []).append(y)
        predictor.groups = {key: sum(values)/len(values) for key, values in groups.items()}
        predictor.counts = {key: len(values) for key, values in groups.items()}
        predictor.global_mean = sum(y for _, y, _ in labelled)/len(labelled)
    elif method == "offline":
        try:
            from sklearn.tree import DecisionTreeRegressor
        except ImportError as error:
            raise RuntimeError("Offline training requires scikit-learn; install requirements-prediction.txt") from error
        fitted = DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=0)
        feature_names = PROFILE_OFFLINE_FEATURES if grouping == "profile" else OFFLINE_FEATURES
        fitted.fit([_vector(f, feature_names) for f, _, _ in labelled], [y for _, y, _ in labelled])
        tree = fitted.tree_
        predictor.tree = dict(feature_names=list(feature_names), children_left=tree.children_left.tolist(),
                              children_right=tree.children_right.tolist(), feature=tree.feature.tolist(),
                              threshold=tree.threshold.tolist(), value=tree.value[:, 0, 0].tolist())
        predictor._validate_tree()
    return predictor


def calibrate(predictor, rows, coverage=0.95):
    """Return a calibrated clone using one-sided empirical residuals.

    Coverage is a target on the calibration distribution, not a guarantee.
    EMA replay is causal and does not leak calibration state into deployment.
    """
    _finite(coverage, "coverage")
    if not 0 < coverage < 1:
        raise ValueError("coverage must be in (0, 1)")
    rows = list(rows)
    labelled = _labelled(rows)
    if not labelled:
        raise ValueError("no valid outputs for calibration")
    replay = deepcopy(predictor)
    residuals, timeline, seen = [], [], set()
    by_id = {f.request_id: (f, y, reason) for f, y, reason in labelled}
    if len(by_id) != len(labelled):
        raise ValueError("duplicate calibration request IDs")
    for i, row in enumerate(rows):
        request_id = (row.get("features") or {}).get("request_id")
        if request_id not in by_id or request_id in seen:
            continue
        seen.add(request_id)
        f, y, reason = by_id[request_id]
        if not predictor._compatible(f):
            raise ValueError("calibration model differs from trained model")
        run = row.get("source_run_order", 0)
        start = row.get("prediction_order", 2*i)
        end = row.get("observation_order", 2*i+1)
        for name, value in (("source_run_order", run), ("prediction_order", start), ("observation_order", end)):
            _integer(value, name)
        if end <= start:
            raise ValueError("calibration observation must follow prediction")
        timeline.extend(((run, start, 0, f, y, reason), (run, end, 1, f, y, reason)))
    # Multiple requests may already be in flight. Update EMA at completion, not
    # immediately after evaluating each row, so their labels cannot leak ahead.
    for _, _, kind, f, y, reason in sorted(timeline, key=lambda event: event[:3]):
        if kind == 0:
            residuals.append((f, y-replay.predict(f).estimated_output_tokens))
        else:
            replay.observe(f, Observation(f.request_id, "ok", y, reason))
    # Finite-sample order statistic, conservative when the sample is tiny.
    def margin(values):
        ordered = sorted(values)
        index = min(len(ordered)-1, math.ceil((len(ordered)+1)*coverage)-1)
        return dict(residual_margin_tokens=max(0, ordered[index]), n=len(ordered))

    global_margin = margin([value for _, value in residuals])
    result = deepcopy(predictor)
    result.calibration = dict(coverage=coverage, **global_margin, method="one_sided_empirical_residual",
                              guarantee=False, ema_deployment_state="training_initial_state")
    if result.grouping == "profile":
        groups = {}
        for features, value in residuals:
            for _, key in _profile_groups(features, response_step=False):
                groups.setdefault(key, []).append(value)
        result.calibration["groups"] = {key: margin(values) for key, values in groups.items()}
        result.calibration["grouping"] = "profile"
        result.calibration["min_group_samples"] = result.min_group_samples
    return result


_CLASSES = {p.method: p for p in (MaxTokensPredictor, LinearPredictor, EMAPredictor, OfflinePredictor)}


def create_predictor(method, artifact=None, alpha=0.3, *, grouping="profile", min_group_samples=3):
    """Build a profile-aware predictor; loaded artifacts retain their own settings."""
    if method not in _CLASSES:
        raise ValueError(f"unknown predictor method: {method}")
    if artifact is not None:
        model = load_predictor(artifact)
        if model.method != method:
            raise ValueError("artifact method does not match requested predictor")
        return model
    kwargs = dict(grouping=grouping, min_group_samples=min_group_samples)
    return EMAPredictor(alpha=alpha, **kwargs) if method == "ema" else _CLASSES[method](**kwargs)


def save_predictor(predictor, path):
    data = predictor.to_dict()
    data["model_version"] = predictor.model_version
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def load_predictor(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or data.get("method") not in _CLASSES:
        raise ValueError("unsupported predictor artifact")
    version = data.pop("model_version", None)
    if version is not None and version != f'{data["method"]}-'+_digest(data)[:16]:
        raise ValueError("predictor artifact checksum mismatch")
    method, state = data["method"], dict(data["state"])
    legacy_state = "grouping" not in state
    observed = state.pop("observed_request_ids", [])
    model = _CLASSES[method](**state, model_ids=data.get("model_ids"))
    model._legacy_state = legacy_state
    if method == "ema":
        model._observed = set(observed)
    _integer(data.get("state_version", 0), "state_version")
    model.state_version = data.get("state_version", 0)
    model.provenance = data.get("provenance", {})
    calibration = data.get("calibration")
    if calibration is not None:
        _finite(calibration["residual_margin_tokens"], "calibration margin")
        if calibration["residual_margin_tokens"] < 0:
            raise ValueError("calibration margin must be nonnegative")
        for group in calibration.get("groups", {}).values():
            _integer(group["n"], "calibration group sample count", 1)
            _finite(group["residual_margin_tokens"], "calibration group margin")
            if group["residual_margin_tokens"] < 0:
                raise ValueError("calibration group margin must be nonnegative")
    model.calibration = calibration
    return model


@dataclass(frozen=True)
class KVConfig:
    layers: int
    kv_heads: int
    key_dim: int
    value_dim: int
    key_bytes: int = 2
    value_bytes: int = 2

    def __post_init__(self):
        for name, value in asdict(self).items():
            _integer(value, name, 1)

    @property
    def bytes_per_token(self):
        return self.layers*self.kv_heads*(self.key_dim*self.key_bytes+self.value_dim*self.value_bytes)


@dataclass(frozen=True)
class KVEstimate:
    request_id: str
    estimated_context_tokens: int
    upper_context_tokens: int | None
    estimated_kv_bytes: int | None
    upper_kv_bytes: int | None
    bytes_per_token: int | None
    interpretation: str = "full_request_sequence_KV_payload_not_incremental_residency_or_RSS"


class KVEstimator:
    def __init__(self, bytes_per_token=None, *, config=None):
        if config is not None:
            if bytes_per_token is not None:
                raise ValueError("supply either KVConfig or bytes_per_token")
            bytes_per_token = config.bytes_per_token
        if bytes_per_token is not None:
            _integer(bytes_per_token, "bytes_per_token", 1)
        self.bytes_per_token = bytes_per_token

    def estimate(self, features, prediction):
        if features.request_id != prediction.request_id:
            raise ValueError("prediction request_id does not match features")
        if prediction.estimated_output_tokens > features.max_output_tokens or (
                prediction.upper_output_tokens is not None and prediction.upper_output_tokens > features.max_output_tokens):
            raise ValueError("prediction exceeds request max_output_tokens")
        point = features.prompt_tokens+prediction.estimated_output_tokens
        upper = None if prediction.upper_output_tokens is None else features.prompt_tokens+prediction.upper_output_tokens
        bpt = self.bytes_per_token
        return KVEstimate(features.request_id, point, upper,
                          point*bpt if bpt is not None else None,
                          upper*bpt if bpt is not None and upper is not None else None, bpt)


def bytes_per_token_from_gguf(path):
    """Theoretical f16 payload for standard full-attention KV, or None if unknown.

    Prefer explicit key/value head dimensions. Sliding-window, recurrent and
    hybrid caches require a layout-specific estimator, not this formula.
    """
    try:
        import metrics
        meta = metrics.gguf_metadata(path)
        if not meta:
            return None
        architecture = meta.get("general.architecture")
        if architecture not in {"llama", "qwen2", "qwen2moe", "qwen3", "qwen3moe"}:
            return None
        prefix = f"{architecture}."
        if any(meta.get(prefix+k) for k in ("attention.sliding_window", "ssm.state_size", "ssm.inner_size")):
            return None
        layers = meta.get(prefix+"block_count")
        heads = meta.get(prefix+"attention.head_count_kv")
        k = meta.get(prefix+"attention.key_length")
        v = meta.get(prefix+"attention.value_length")
        if k is None or v is None:
            embedding, query_heads = meta.get(prefix+"embedding_length"), meta.get(prefix+"attention.head_count")
            if type(embedding) is not int or type(query_heads) is not int or query_heads <= 0 or embedding % query_heads:
                return None
            k = embedding//query_heads if k is None else k
            v = embedding//query_heads if v is None else v
        return KVConfig(layers, heads, k, v).bytes_per_token
    except (OSError, ValueError, TypeError, KeyError, EOFError, struct.error):
        return None
