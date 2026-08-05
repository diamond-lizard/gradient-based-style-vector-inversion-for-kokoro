"""Process entry point: invokes cli.py's command, exiting quietly and with
the application-error status code on a keyboard interrupt, rather than
letting the command-line library print its own default interrupt message.
"""

import sys

import click

from style_vector_inversion.cli import cli


def main() -> None:
    """Invoke the command-line command, suppressing the library's own interrupt message.

    Runs with the command-line library's own standalone mode disabled,
    specifically so a keyboard interrupt reaches this outermost point as
    a plain exception to be exited from quietly here, at the
    application-error status code, instead of letting that library print
    its own default interrupt message first. Every other outcome --
    successful completion, --help, a usage error, or an application
    error already raised elsewhere as a SystemExit -- is translated back
    into exactly the same outcome standalone mode would have produced on
    its own.
    """
    try:
        exit_code = cli.main(standalone_mode=False)
    except click.exceptions.Abort:
        sys.exit(1)
    except click.ClickException as error:
        error.show()
        sys.exit(error.exit_code)
    else:
        sys.exit(exit_code if isinstance(exit_code, int) else 0)


if __name__ == "__main__":
    main()
