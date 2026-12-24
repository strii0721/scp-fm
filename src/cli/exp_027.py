"""Run the paired Pop-FM evaluation on scBIG splits."""

from src.cli.reconstruction import main
from src.data import scbig as dataset
from src.evaluation import scbig as evaluator

if __name__ == "__main__":
    main("scbig", dataset=dataset, evaluator=evaluator, module="src.cli.exp_027")
