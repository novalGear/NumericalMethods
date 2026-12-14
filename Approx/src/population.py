"""Load the local U.S. population fixtures for the two forecast experiments."""

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Observation:
    year: int
    population: int


@dataclass(frozen=True)
class PopulationData:
    history: tuple[Observation, ...]
    control: Observation
    modern_history: tuple[Observation, ...] = ()
    modern_control: Observation | None = None

    def __post_init__(self) -> None:
        control = self.modern_control
        if control is None:
            return
        if not self.modern_history:
            raise ValueError("A modern control observation requires a modern history")
        if type(control.year) is not int or type(control.population) is not int or control.population <= 0:
            raise ValueError("A modern control requires an integer year and a positive integer population")
        latest = max(node.year for node in self.modern_history)
        if control.year <= latest:
            raise ValueError(f"Modern control year {control.year} must follow the latest training year {latest}")


def _read_observations(
    path: Path, years: tuple[int | None, ...], *, optional: bool = False
) -> tuple[Observation, ...]:
    """Read one row per expected year; a None entry leaves its year unconstrained."""
    try:
        source = path.open(encoding="utf-8", newline="")
    except FileNotFoundError:
        if optional:
            return ()
        raise

    observations: list[Observation] = []
    with source:
        reader = csv.reader(source, strict=True)
        try:
            if next(reader, None) != ["year", "population"]:
                raise ValueError(f"{path}: expected CSV header year,population")
            for row in reader:
                location = f"{path}:{reader.line_num}"
                if len(row) != 2:
                    raise ValueError(f"{location}: expected two fields: year,population")
                try:
                    if not all(field.isascii() and field.isdecimal() for field in row):
                        raise ValueError
                    year, population = map(int, row)
                except ValueError as exc:
                    raise ValueError(f"{location}: expected integer year and population") from exc
                if population <= 0:
                    raise ValueError(f"{location}: population must be positive")
                observations.append(Observation(year, population))
        except (csv.Error, UnicodeError) as exc:
            raise ValueError(f"{path}: invalid UTF-8 CSV: {exc}") from exc

    if len(observations) != len(years):
        raise ValueError(f"{path}: expected {len(years)} data rows, found {len(observations)}")
    for observation, expected_year in zip(observations, years):
        if expected_year is not None and observation.year != expected_year:
            raise ValueError(
                f"{path}: expected year {expected_year} in order, found {observation.year}"
            )
    return tuple(observations)


def load_population(data_dir: Path) -> PopulationData:
    """Load ordered training histories and isolated holdouts without network access.

    The textbook files are required. The modern census extension and its
    control may be omitted, but a modern control requires the extension and
    must be strictly later than its last training year.
    """
    history = _read_observations(data_dir / "population.csv", tuple(range(1910, 2001, 10)))
    (control,) = _read_observations(data_dir / "population_control.csv", (2010,))
    extension = _read_observations(
        data_dir / "population_modern_census.csv", (2010, 2020), optional=True
    )
    modern_control_path = data_dir / "population_modern_control.csv"
    modern_holdout = _read_observations(modern_control_path, (None,), optional=True)

    return PopulationData(
        history=history,
        control=control,
        modern_history=history + extension if extension else (),
        modern_control=modern_holdout[0] if modern_holdout else None,
    )
