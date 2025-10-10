"""Early stopping utilities."""


class EarlyStopper:
    """
    Early stopping utility to prevent overfitting.
    
    Args:
        patience: Number of epochs to wait for improvement
        min_delta: Minimum change to qualify as improvement
        mode: 'min' for loss, 'max' for accuracy
    """
    
    def __init__(self, patience: int = 6, min_delta: float = 1e-5, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        
        self.best_score = None
        self.counter = 0
        self.best_epoch = 0
        
        if mode == 'min':
            self.is_better = lambda new, best: new < (best - min_delta)
        elif mode == 'max':
            self.is_better = lambda new, best: new > (best + min_delta)
        else:
            raise ValueError(f"mode must be 'min' or 'max', got {mode}")
    
    def __call__(self, score: float, epoch: int) -> bool:
        """
        Check if training should stop early.
        
        Args:
            score: Current validation score
            epoch: Current epoch number
            
        Returns:
            True if training should stop, False otherwise
        """
        
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return False
        
        if self.is_better(score, self.best_score):
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience
    
    def reset(self):
        """Reset early stopping state."""
        self.best_score = None
        self.counter = 0
        self.best_epoch = 0
