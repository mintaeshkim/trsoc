"""Plot the learned-reference experiment."""

if __package__:
    from . import plotting
else:
    import plotting


if __name__ == "__main__":
    plotting.main(experiment=2)
