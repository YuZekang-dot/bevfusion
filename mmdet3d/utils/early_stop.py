try:  # MMCV 1.x
    from mmcv.runner import HOOKS, Hook  # type: ignore
except Exception:  # MMEngine fallback or lint-only env
    try:
        from mmengine.hooks import Hook  # type: ignore
        from mmengine.registry import HOOKS  # type: ignore
    except Exception:  # Last-resort no-op registry for static analysis
        class _DummyRegistry:
            def register_module(self, *args, **kwargs):
                def _wrap(cls):
                    return cls
                return _wrap

        HOOKS = _DummyRegistry()  # type: ignore

        class Hook:  # type: ignore
            pass


@HOOKS.register_module()
class EarlyStoppingHook(Hook):
    def __init__(self, metric_keys=("mAP@0.5", "acc@0.5"), patience=5):
        self.metric_keys = metric_keys
        self.patience = patience
        self.best = None
        self.bad_epochs = 0

    def before_run(self, runner):
        self.best = None
        self.bad_epochs = 0

    def after_val_epoch(self, runner):
        # try get metrics from runner.log_buffer.output
        log = runner.log_buffer.output.copy()
        score = None
        for key in self.metric_keys:
            if key in log:
                score = log[key]
                break
        if score is None:
            return
        if self.best is None or score > self.best:
            self.best = score
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
            if self.bad_epochs >= self.patience:
                runner.logger.info(
                    f"Early stopping triggered: no improvement in {self.patience} epochs."
                )
                runner._max_iters = runner.iter
                runner._max_epochs = runner.epoch
