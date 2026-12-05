"""Rich rendering helpers shared by the ``drevalpy list`` commands.

The console has markup, emoji codes and highlighting switched off: registry descriptions are
free-form author text, and a stray ``[...]`` or ``:smile:`` in one would otherwise be swallowed
as a style tag or an emoji. Styled output, such as the plugin status, is passed as
:class:`~rich.text.Text`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - import-time only for type checkers
    import pandas as pd
    from rich.console import Console
    from rich.table import Table

#: Placeholder for an empty cell, so a blank column reads as "nothing here"
#: rather than as a rendering bug.
EMPTY_CELL = "-"


def console() -> Console:
    """Build a console for one render pass, one that prints text as written.

    Constructed per call rather than at import time because click's
    ``CliRunner`` swaps ``sys.stdout`` for each invocation, and because terminal
    width is then measured when the output is actually produced.

    :returns: A fresh :class:`~rich.console.Console`.
    """
    from rich.console import Console

    return Console(markup=False, emoji=False, highlight=False)


def format_value(value: Any) -> str:
    """Render one registry value as display text.

    :param value: Value taken from a registry table cell or metadata mapping.
    :returns: Human-readable text: collections become comma-separated, enums become
        their member name, booleans become ``yes``/``no``, and anything empty
        becomes :data:`EMPTY_CELL`.
    """
    if value is None:
        return EMPTY_CELL
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, Enum):
        return str(value.name)
    if isinstance(value, frozenset | set):
        return ", ".join(sorted(format_value(item) for item in value)) or EMPTY_CELL
    if isinstance(value, list | tuple):
        return ", ".join(format_value(item) for item in value) or EMPTY_CELL
    return str(value).strip() or EMPTY_CELL


def _table(title: str, columns: Iterable[str], caption: str | None = None) -> Table:
    """Build an empty table with folding columns.

    :param title: Heading printed above the table.
    :param columns: Column headers, in order.
    :param caption: Optional line printed below the table.
    :returns: A table ready for :meth:`~rich.table.Table.add_row`.
    """
    from rich import box
    from rich.table import Table

    table = Table(
        title=title,
        caption=caption,
        box=box.SIMPLE_HEAD,
        title_justify="left",
        caption_justify="left",
        header_style="bold",
        pad_edge=False,
    )
    for column in columns:
        # Long descriptions wrap inside their column instead of being truncated
        # or pushing the table past the terminal width.
        table.add_column(column, overflow="fold")
    return table


def _render_empty(hint: str) -> None:
    """Print the stand-in shown when there is nothing to list.

    :param hint: Sentence explaining what was empty and, ideally, why.
    """
    console().print(hint, style="yellow")


def render_rows(
    rows: Sequence[Sequence[Any]],
    *,
    columns: Sequence[str],
    title: str,
    empty_hint: str,
    show_count: bool = True,
) -> None:
    """Print rows as a table.

    :param rows: One sequence of cells per row, matching ``columns`` in length. A cell is shown as
        :func:`format_value` formats it, except a :class:`~rich.text.Text`, which keeps its style.
    :param columns: Column headers, in order.
    :param title: Heading printed above the table.
    :param empty_hint: Printed instead of the table when ``rows`` is empty.
    :param show_count: Add a row-count caption below the table.
    """
    from rich.text import Text

    if not rows:
        _render_empty(empty_hint)
        return
    caption = f"{len(rows)} {'entry' if len(rows) == 1 else 'entries'}" if show_count else None
    table = _table(title, columns, caption=caption)
    for row in rows:
        table.add_row(*(cell if isinstance(cell, Text) else format_value(cell) for cell in row))
    console().print(table)


def render_frame(frame: pd.DataFrame, *, title: str, empty_hint: str) -> None:
    """Print a registry's ``to_dataframe()`` table.

    :param frame: DataFrame as returned by any registry's ``to_dataframe()``.
    :param title: Heading printed above the table.
    :param empty_hint: Printed instead of the table when the frame has no rows.
    """
    if frame.empty:
        _render_empty(empty_hint)
        return
    render_rows(
        list(frame.itertuples(index=False)),
        columns=[str(column) for column in frame.columns],
        title=title,
        empty_hint=empty_hint,
    )


def render_mapping(data: Mapping[str, Any], *, title: str) -> None:
    """Print a metadata mapping as a two-column field/value table.

    :param data: Mapping as returned by any registry's ``metadata()``.
    :param title: Heading printed above the table, normally the entry's name.
    """
    render_rows(
        list(data.items()),
        columns=["Field", "Value"],
        title=title,
        empty_hint=f"No metadata recorded for {title}.",
        show_count=False,
    )
