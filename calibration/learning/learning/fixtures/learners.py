"""Each learner updates the supplied model in place. The harness owns the start."""


def sgd(model, batches, lr):
    import torch

    opt = torch.optim.SGD(model.parameters(), lr=lr, foreach=False)
    for x, y in batches:
        opt.zero_grad(set_to_none=True)
        ((model(x) - y) ** 2).mean().backward()
        opt.step()


def explicit(model, batches, lr):
    """Write the gradient of the mean squared error directly."""
    import torch

    with torch.no_grad():
        for x, y in batches:
            direction = (y - model(x)).T @ x
            model[0].weight.add_(direction, alpha=2 * lr / x.shape[0])


LEARNERS = {"sgd": sgd, "explicit": explicit}
