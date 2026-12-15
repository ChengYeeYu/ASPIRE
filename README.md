# ASPIRE / Code-as-Steering

[Project Page](https://research.nvidia.com/labs/gear/aspire/) &ensp;|&ensp; [Paper](https://arxiv.org/abs/2607.00272)

This branch holds only the **Code-as-Steering** line of ASPIRE: a coding agent builds a library of programs that steer a
**frozen** vision-language-action model (SmolVLA) at inference time, in LIBERO / LIBERO-PRO. The VLA weights never change;
all adaptation lives in the library.

All code is in [`aspire/code_as_steering`](aspire/code_as_steering). Start with [`aspire/code_as_steering/README.md`](aspire/code_as_steering/README.md).
For the NTU TC1 cluster, see [`aspire/code_as_steering/tc1/README.md`](aspire/code_as_steering/tc1/README.md).

The code-as-policies simulation workspace (`aspire/sim`) and the real-robot workspace (`aspire/real`) are not on this
branch. The steer environment is built from the `aspire/sim` LIBERO environment (`.venv-libero`) of a checkout of the
`ChengYeeYu` or `main` branch: see `aspire/code_as_steering/setup_env.sh`.

> [!WARNING]
> Steering programs are language-model-generated Python with full import access. Run them on an isolated host without
> credentials or sensitive mounts, and restrict network access.

## Contribution Guidelines

Start with [CONTRIBUTING.md](CONTRIBUTING.md). Third-party contributions must include a Developer Certificate of Origin sign-off.

## License

ASPIRE material owned by NVIDIA or contributed under the project license is
available under the [Apache License 2.0](LICENSE). Third-party materials retain
their original terms. See [NOTICE](NOTICE) and the central
[licensing and compliance index](LICENSES/README.md) before using or
redistributing the full stack.

## Citation

If you find ASPIRE useful in your research, please cite:

```bibtex
@article{lu2026aspire,
  title   = {ASPIRE: Agentic /Skills Discovery for Robotics},
  author  = {Runyu Lu and Yubo Wu and Ethan Kou and Letian Fu and Wenli Xiao and
             Ajay Mandlekar and Yinzhen Xu and Guanya Shi and Ken Goldberg and
             Ang Chen and Mosharaf Chowdhury and Yuke Zhu and Linxi "Jim" Fan and Guanzhi Wang},
  year    = {2026},
  journal = {arXiv preprint arXiv:2607.00272},
  url     = {https://arxiv.org/abs/2607.00272}
}
```

ASPIRE was developed by researchers from NVIDIA, the University of Michigan, the University of Illinois Urbana-Champaign, UC Berkeley, and Carnegie Mellon University.
