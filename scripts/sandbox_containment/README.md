# Testing the sandbox from the inside

Every score in this project comes from running commands that a model wrote.
That makes isolation part of the measurement, for two reasons.

- **Safety.** A model's output is untrusted code. Training alone runs hundreds
  of thousands of sampled commands, and in real use the model also reads the
  user's file, whose contents can steer what it writes. A command must not be
  able to touch the machine.
- **Correctness of the score.** The evaluator has to tell two failures apart:
  the model's command was wrong, or the sandbox itself failed to start. If the
  second is scored as the first, a fault in the machine becomes a fault of the
  model. One run did exactly that and turned about 43,000 verdicts invalid
  before it was caught. So a box that cannot start raises an error and is never
  counted as a wrong answer.

The sandbox is [`src/sandbox.py`](../../src/sandbox.py). This folder holds the
two programs that test it: an attacker that runs inside the box in Vim's place,
and a replay that checks every recorded verdict again after an upgrade. This
page also keeps the reasoning behind the design and what it measured.

Part of [vimBot](../../README.md). Everything measured here was measured on one
machine, named under [Results](#results). None of it is a claim about other
kernels, distributions or hardware.

## The idea

The earlier design started with the whole machine and took things away: a
static screen over the command text, Vim's restricted mode, and `'nowrite'`. All
three sit in or before Vim, so one memory bug in Vim gets past all of them.
Even without such a bug, that design was bypassed sixteen ways in testing.

The current design starts with an empty system and adds only what Vim needs. It
assumes Vim is already compromised, and it stops trying to prevent an escape
and makes one harmless instead. A path that is not mounted does not exist for
the process inside, which also covers the problems nobody has found yet. The
screen stays, with a different job: deciding which commands are admissible.

## What a compromised Vim can do

`attacker.py` is a small program that runs where Vim would run and tries each of
these. It never opens a real secret: the targets are canary files the test
creates, or checks that a path exists.

| It tries to… | The wrapper this replaced | The box without its syscall filter | The box |
|---|---|---|---|
| Read the home directory: keys, saved credentials, shell history | yes | no | no |
| Read the repository and its run outputs | yes | no | no |
| Read the machine's other drives | yes | no | no |
| Write anywhere outside its scratch directory | yes | no | no |
| Open kernel and GPU device files | yes | no | no |
| Reach the internet | yes | no | no |
| Connect to desktop and system sockets | yes | no | no |
| Start a program of the host system | yes | no | no |
| Remount `/` as writable | yes | no | no |
| Signal the process that started it | yes | no | no |
| Create a socket of any kind | yes | yes | no |
| Fork, or run another program | yes | yes | no |
| Plant a symbolic link or a FIFO where the result is read | yes | yes | no |
| Write to its own scratch directory | yes | yes | yes |

[`tests/test_box.py`](../../tests/test_box.py) runs the attacker inside the box
with the filter on and with it off, and pins every "no" in the last two
columns. It also runs the attacker once outside the box, to prove that a "no"
from inside means the box refused and not that the attacker is broken. The
first column was recorded before the old wrapper was removed, and can no longer
be re-run.

## How a call runs

When the harness starts, a small helper process parks in an empty network
namespace and an empty inter-process (IPC) namespace. Every call joins those
two. Then, on each call, four programs start in a chain. Each one sets
something on its own process and replaces itself with the next, so Vim cannot
start without the restrictions before it.

| Program | Its job |
|---|---|
| `prlimit` | Sets the limits: memory, file size, open files, processor time, and no crash dumps |
| `nsenter` | Joins the helper's user, IPC and network namespaces |
| `bwrap` ([bubblewrap](https://github.com/containers/bubblewrap)) | Builds the private filesystem, drops every privilege, and loads the syscall filter last |
| `vim.basic` | The untrusted program. It enforces nothing |

What Vim sees is a new mount table with almost nothing in it:

```
On the host                Inside the box
/                          /                    empty, read-only
├── home/                  ├── bin, lib, lib64  links into usr
├── other drives           ├── usr/             read-only
├── run/, tmp/             ├── etc/ld.so.cache  read-only
└── usr/, etc/, dev/       ├── dev/null, dev/urandom
                           └── work/            the only writable place
```

After the call, the harness reads the result as hostile data. It follows no
links, never blocks, and accepts only a regular file under a size cap.

**Telling a failed start from a wrong answer.** Whether Vim started at all is
read from bubblewrap's status record, which Vim can neither reach nor forge. It
is not read from the return code, because a return code of 1 also means "Vim
rejected the command". The harness retries a failed start, then raises an
error. A caller sees three distinct outcomes: the command was valid, the
command was invalid, or the sandbox could not run it.

## Choices, and what was rejected

| Choice | Picked | Rejected | Why |
|---|---|---|---|
| How to build the box | bubblewrap | Hand-written `unshare` and `mount` calls | The hand-written version ran at half the throughput and had no syscall filter |
| Network and IPC namespaces | One pair shared for the life of the harness | A new pair per call | The kernel frees IPC namespaces at about 8 a second against about 450 a second created, so per-call ones hit the per-user limit after about 7 minutes at full rate |
| A syscall not on the list | Refuse it | Kill the process | A kill produced crash dumps and false "invalid" verdicts. Refusing contains just as well |
| Which Vim | `vim.basic` | A build with a graphical interface | No clipboard and no display connection, and the same result on all 22,909 reference commands |
| How to tell a failed start | bubblewrap's status record | The return code | See above |
| Large real files | Limits that scale with the text | Fixed caps | A real file must not be refused for being big |

## Results

All measured on the development machine, on the processor only, with these
versions: Vim 8.2, bubblewrap 0.6.1, util-linux 2.37.2, Linux 5.15 under WSL2.

| Measure | Result on that machine |
|---|---|
| Sustained load | 188,727 real executor calls in a row at about 420 a second: no failed start, no timeout, identical results on all three passes |
| Verdicts on 22,909 reference commands, against the old wrapper | None differ, in validity or in the resulting text |
| Verdicts on 40,000 commands sampled from the model as released | 29 commands that used to run into the 5-second timeout now return, and one of them changed its verdict as a result. Nothing else differs |
| A 79-character command that grows the text to 1 GiB | Stops in under a second with an out-of-memory error, the text intact. The old wrapper returned the gigabyte as a valid result |
| Cost | 16.8 ms a call, about 3 ms more than the same Vim under the old wrapper |

These show that the box held under that load, there. They do not show that it
cannot fail: a run of calls with no failed start is evidence, not a guarantee.

## After an upgrade

The syscall filter refuses what it does not know, and a refused call can change
Vim's behavior with no visible error. A diff of verdicts is the only way to see
it. After any Vim, C library or kernel upgrade:

```bash
python3 scripts/sandbox_containment/replay.py --baseline verdicts.jsonl --passes 3
```

The baseline is one JSON object per line: what to run (`buffer_before`,
`command`, `mode`, `cursor`), which group it belongs to (`kind`), and the
verdict recorded earlier (`valid`, `timeout`, and `buffer_sha`, a hash of the
resulting text). The project's own baseline is not published. Use more calls
in total than the per-user namespace limit (187,835 here) when checking a
change to how namespaces are created, because that failure does not show in a
short run.

## Limits

- A kernel bug reachable through the 57 allowed system calls still gets out.
  The next wall would be a virtual machine.
- The filter is written for x86-64, and it is brittle: a Vim or C library update
  can need a new system call. That is why `replay.py` exists.
- The scratch directory is capped per file, not in total.
- It has run on one machine. Inside the box there is no `/proc`, so a failure
  has to be traced from outside.

## Traps worth knowing

- **Benchmark past the namespace limit.** Per-call IPC namespaces passed every
  short run, then failed with `ENOSPC` after about 200,000 calls.
- **A return code of 1 means nothing on its own.** `bwrap` and `nsenter` also
  return it when they cannot start.
- **A core limit of 0 does not stop a piped crash handler.** Only exactly 1
  does.
- **`bwrap` options apply in order.** Anything mounted has to come before
  `--remount-ro /`.
- **Reference commands are not enough to build the allowlist.** Only garbage
  commands reached `mkdir`, `getdents64`, `fcntl`, `umask` and
  `clock_nanosleep`.
- **Use `poll`, not `select`, in code that starts inside a harness.** `select`
  fails on a file descriptor numbered 1024 or above, and a training process
  easily has one.
