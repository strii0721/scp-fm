"""Run the paired Pop-FM evaluation on PopPert splits."""

from src.cli.reconstruction import main
from src.data import poppert as dataset
from src.evaluation import poppert as evaluator

if __name__ == "__main__":
    main("poppert", dataset=dataset, evaluator=evaluator, module="src.cli.exp_029")
