# util.py
from optuna.samplers import QMCSampler, TPESampler
import optuna

class HybridSampler:
    """Hybrid sampler: Sobol for exploration, TPE for exploitation."""
    
    def __init__(self, exploration_trials=10, seed=42):
        self.exploration_trials = exploration_trials
        self.seed = seed
        
        self.sobol_sampler = QMCSampler(qmc_type="sobol", seed=seed)
        self.tpe_sampler = TPESampler(
            seed=seed,
            n_startup_trials=0,  # TPE starts immediately
            n_ei_candidates=24
        )
    
    def sample_independent(self, study, trial, param_name, param_distribution):
        """Sample a parameter using the appropriate sampler."""
        if trial.number < self.exploration_trials:
            # Use Sobol for exploration
            return self.sobol_sampler.sample_independent(study, trial, param_name, param_distribution)
        else:
            # Use TPE for exploitation
            return self.tpe_sampler.sample_independent(study, trial, param_name, param_distribution)
    
    def sample_relative(self, study, trial, search_space):
        """Sample relative parameters."""
        if trial.number < self.exploration_trials:
            return self.sobol_sampler.sample_relative(study, trial, search_space)
        else:
            return self.tpe_sampler.sample_relative(study, trial, search_space)
    
    def infer_relative_search_space(self, study, trial):
        """Infer relative search space."""
        if trial.number < self.exploration_trials:
            return self.sobol_sampler.infer_relative_search_space(study, trial)
        else:
            return self.tpe_sampler.infer_relative_search_space(study, trial)
    
    # Add missing required methods
    def before_trial(self, study, trial):
        """Called before a trial starts."""
        # Add sampler suffix to trial user_attrs for tracking
        if trial.number < self.exploration_trials:
            trial.set_user_attr("sampler", "sobol")
            return self.sobol_sampler.before_trial(study, trial)
        else:
            trial.set_user_attr("sampler", "tpe")
            return self.tpe_sampler.before_trial(study, trial)
    
    def after_trial(self, study, trial, state, values):
        """Called after a trial finishes."""
        if trial.number < self.exploration_trials:
            return self.sobol_sampler.after_trial(study, trial, state, values)
        else:
            return self.tpe_sampler.after_trial(study, trial, state, values)
    
    def should_prune(self, study, trial):
        """Determine if trial should be pruned."""
        if trial.number < self.exploration_trials:
            return self.sobol_sampler.should_prune(study, trial)
        else:
            return self.tpe_sampler.should_prune(study, trial)
    
    def reseed_rng(self, seed):
        """Reseed the random number generator."""
        self.seed = seed
        self.sobol_sampler.reseed_rng(seed)
        self.tpe_sampler.reseed_rng(seed)