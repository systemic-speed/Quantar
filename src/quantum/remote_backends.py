"""Multi-backend execution for Quantar circuits.

One interface, many places to run a circuit:

* :class:`LocalBackend` runs OpenQASM 3 on Quantar's own simulator.
* :class:`QiskitBackend` uses ``qiskit``/``qiskit-aer`` locally and
  ``qiskit-ibm-runtime`` to send circuits to IBM Quantum.
* :class:`PennyLaneBackend` runs QASM 3 on any installed PennyLane device.
* :class:`QbraidBackend` submits QASM 3 through ``qbraid`` to IonQ, IQM,
  Rigetti, AWS Braket and other providers.
* :class:`IBMBackend` is Qiskit Runtime as a named provider.
* :class:`RemoteBackend` (alias ``GenericBackend``) covers any REST-style
  runtime, and :class:`FunctionBackend` wraps any callable.

All of them share :meth:`Backend.run`, which accepts either an OpenQASM 3
string or a recorded Quantar gate history and returns measurement counts::

    import quantum

    quantum.backends.list()                       # what is available
    counts = quantum.backends.run(qc.op_hist, num_qubits=qc.num_qubits)
    counts = quantum.backends.run(qasm, backend="ibm", shots=2048)

The REST client is implemented in Rust when ``quantum.quantar_kernels`` is
available, with a pure-``urllib`` fallback otherwise.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

_DONE_STATES = {
    "completed", "done", "finished", "success", "succeeded", "ready",
}
_FAILED_STATES = {
    "failed", "error", "cancelled", "canceled", "cancelled", "rejected",
}

# Provider presets. Anything here can be overridden in a constructor or by
# registering a new preset with ``register_preset``.
PRESETS: dict[str, dict[str, Any]] = {
    "generic": {
        "base_url": "",
        "headers": {},
        "submit_path": "/jobs",
        "submit_payload": {"qasm": "{qasm}", "shots": "{shots}"},
        "job_id_paths": ["id", "job_id", "job.id"],
        "status_path": "/jobs/{job_id}",
        "results_path": "/jobs/{job_id}/results",
        "devices_path": "/devices",
        "sample_paths": [],
    },
    "ibm": {
        "base_url": "https://quantum.cloud.ibm.com/api/v1",
        "token_url": "https://iam.cloud.ibm.com/identity/token",
        "token_fields": {
            "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
            "apikey": "{api_key}",
        },
        "headers": {"IBM-API-Version": "2026-04-15"},
        "submit_path": "/jobs",
        "submit_payload": {
            "program_id": "sampler",
            "backend": "{backend}",
            "params": {"pubs": [["{qasm}", None, "{shots}"]], "version": 2},
        },
        "job_id_paths": ["id", "job_id"],
        "status_path": "/jobs/{job_id}",
        "results_path": "/jobs/{job_id}/results",
        "devices_path": "/backends",
        "sample_paths": [
            "results.0.data.c.samples",
            "results.0.data.samples",
            "data.c.samples",
        ],
    },
}

_ENV_KEYS = {
    "ibm": (
        "IBM_QUANTUM_API_KEY",
        "IBMQ_API_TOKEN",
        "QISKIT_IBM_TOKEN",
        "IBM_CLOUD_API_KEY",
    ),
}


def register_preset(name: str, config: dict[str, Any]) -> None:
    """Add or replace a provider preset (useful for in-house runtimes)."""
    PRESETS[name] = dict(config)


def _kernels() -> Any:
    try:
        from quantum import backend as quantum_backend

        return quantum_backend.get_backend_module()
    except Exception:
        return None


def _expand(value: Any, mapping: dict[str, Any]) -> Any:
    """Replace ``{name}`` placeholders recursively with values from mapping."""
    if isinstance(value, str):
        result = value
        for key, replacement in mapping.items():
            result = result.replace("{" + key + "}", str(replacement))
        return result
    if isinstance(value, dict):
        return {key: _expand(item, mapping) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_expand(item, mapping) for item in value]
    return value


def _get_path(value: Any, path: str) -> Any:
    """Read a dotted path, where numeric segments index into lists."""
    current = value
    for segment in path.split("."):
        if not segment:
            continue
        if isinstance(current, dict):
            if segment not in current:
                return None
            current = current[segment]
        elif isinstance(current, (list, tuple)):
            try:
                current = current[int(segment)]
            except (ValueError, IndexError):
                return None
        else:
            return None
    return current


def _sample_key(sample: Any) -> str:
    if isinstance(sample, int):
        return format(sample, "b")
    if isinstance(sample, dict):
        for key in ("bitstring", "bits", "value", "state", "shots"):
            if key in sample:
                return _sample_key(sample[key])
        return json.dumps(sample, sort_keys=True)
    text = str(sample).strip()
    if text.lower().startswith(("0x", "0X")):
        try:
            return format(int(text, 16), "b")
        except ValueError:
            return text
    cleaned = text.replace(" ", "")
    if cleaned and set(cleaned) <= {"0", "1"}:
        return cleaned
    return text


def counts_from_results(results: Any, sample_paths: list[str] | None = None) -> dict[str, int]:
    """Normalize the many result shapes into ``{bitstring: count}``."""
    samples: list[str] = []

    def gather(value: Any) -> None:
        if isinstance(value, list):
            for item in value:
                if isinstance(item, (list, dict)):
                    gather(item)
                else:
                    samples.append(_sample_key(item))
        elif isinstance(value, dict):
            for key, entry in value.items():
                if key in ("samples", "memory", "shots"):
                    if isinstance(entry, list):
                        for item in entry:
                            samples.append(_sample_key(item))
                        continue
                if key in ("counts", "measurement_counts", "histogram") and isinstance(entry, dict):
                    for bitstring, count in entry.items():
                        if isinstance(count, int):
                            samples.extend([_sample_key(bitstring)] * min(count, 1_000_000))
                    continue
                if isinstance(entry, (list, dict)):
                    gather(entry)

    if sample_paths:
        for path in sample_paths:
            found = _get_path(results, path)
            if found is not None:
                gather(found)
                if samples:
                    break
    if not samples:
        gather(results)
    counts: dict[str, int] = {}
    for sample in samples:
        counts[sample] = counts.get(sample, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def to_qasm(
    qasm_or_gates: Any,
    num_qubits: int | None = None,
    circuit_name: str = "quantar",
) -> str:
    """Accept a QASM string or a recorded gate history."""
    if isinstance(qasm_or_gates, str):
        return qasm_or_gates
    from quantum.qasm import to_openqasm3

    if num_qubits is None:
        highest = 0
        for gate in qasm_or_gates:
            for index in list(getattr(gate, "controls", [])) + list(getattr(gate, "targets", [])):
                highest = max(highest, int(index) + 1)
        num_qubits = max(highest, 1)
    return to_openqasm3(num_qubits, circuit_name, qasm_or_gates)


class BackendError(RuntimeError):
    """A backend could not run a circuit."""


class Backend:
    """Base class for every Quantar backend."""

    name = "backend"

    @property
    def available(self) -> bool:
        return True

    def run(self, qasm_or_gates: Any, **kwargs: Any) -> dict[str, int]:
        raise NotImplementedError


class FunctionBackend(Backend):
    """Turn any callable into a backend: ``fn(qasm, shots=...) -> counts``."""

    def __init__(self, name: str, runner: Callable[..., dict[str, int]]) -> None:
        self.name = name
        self.runner = runner

    @property
    def available(self) -> bool:
        return callable(self.runner)

    def run(self, qasm_or_gates: Any, **kwargs: Any) -> dict[str, int]:
        qasm = to_qasm(
            qasm_or_gates,
            num_qubits=kwargs.pop("num_qubits", None),
            circuit_name=kwargs.pop("circuit_name", "quantar"),
        )
        result = self.runner(qasm, **kwargs)
        if not isinstance(result, dict):
            raise BackendError(f"backend {self.name!r} did not return counts")
        return result


class LocalBackend(Backend):
    """Run OpenQASM 3 on Quantar's simulator (Python or Rust backend)."""

    def __init__(self, simulator: str | None = None) -> None:
        self.name = "local"
        self.simulator = simulator or os.environ.get("QUANTAR_LOCAL_SIMULATOR", "python")

    @property
    def available(self) -> bool:
        try:
            import quantum.parse_qasm  # noqa: F401
        except Exception:
            return False
        return True

    def run(self, qasm_or_gates: Any, **kwargs: Any) -> dict[str, int]:
        qasm = to_qasm(
            qasm_or_gates,
            num_qubits=kwargs.pop("num_qubits", None),
            circuit_name=kwargs.pop("circuit_name", "quantar"),
        )
        shots = int(kwargs.pop("shots", 1024))
        import numpy as np

        from quantum import backend as quantum_backend
        from quantum.kernels import sample_counts
        from quantum.parse_qasm import parse_qasm

        previous = quantum_backend.get_backend()
        try:
            quantum_backend.use_backend(self.simulator)
            computer = parse_qasm(qasm)
            probabilities = np.abs(np.asarray(computer.state_vector).ravel()) ** 2
            total = probabilities.sum()
            if total > 0:
                probabilities = probabilities / total
            sampled = sample_counts(probabilities, shots, computer.dimension)
            return {
                f"{index:0{computer.num_qubits}b}": int(count)
                for index, count in enumerate(sampled)
                if count
            }
        finally:
            quantum_backend.use_backend(previous)


class RemoteBackend(Backend):
    """Configurable REST client shared by all hosted quantum providers."""

    preset = "generic"

    def __init__(
        self,
        *,
        name: str | None = None,
        provider: str | None = None,
        backend: str | None = None,
        api_key: str | None = None,
        token: str | None = None,
        base_url: str | None = None,
        headers: dict[str, Any] | None = None,
        token_url: str | None = None,
        token_fields: dict[str, Any] | None = None,
        token_style: str | None = None,
        submit_path: str | None = None,
        submit_payload: Any = None,
        job_id_paths: list[str] | None = None,
        status_path: str | None = None,
        results_path: str | None = None,
        devices_path: str | None = None,
        sample_paths: list[str] | None = None,
        auth_header: str = "Authorization",
        auth_scheme: str = "Bearer",
        shots: int = 1024,
        timeout: float = 120.0,
        poll_seconds: float = 5.0,
        max_wait: float = 1800.0,
        **options: Any,
    ) -> None:
        self.provider = provider or self.preset
        config = dict(PRESETS.get(self.provider, PRESETS["generic"]))
        config.update({key: value for key, value in {
            "base_url": base_url,
            "headers": headers,
            "token_url": token_url,
            "token_fields": token_fields,
            "token_style": token_style,
            "submit_path": submit_path,
            "submit_payload": submit_payload,
            "job_id_paths": job_id_paths,
            "status_path": status_path,
            "results_path": results_path,
            "devices_path": devices_path,
            "sample_paths": sample_paths,
        }.items() if value is not None})
        self.config: dict[str, Any] = config
        self.options = options
        self.name = name or self.provider
        self.backend = backend or options.get("device") or os.environ.get(
            f"{self.provider.upper()}_QUANTUM_BACKEND"
        )
        self.api_key = api_key or self._api_key_from_env()
        self.token = token
        self.auth_header = auth_header
        self.auth_scheme = auth_scheme
        self.shots = int(shots)
        self.timeout = timeout
        self.poll_seconds = poll_seconds
        self.max_wait = max_wait

    def _api_key_from_env(self) -> str | None:
        for key in _ENV_KEYS.get(self.provider, (f"{self.provider.upper()}_API_KEY",)):
            value = os.environ.get(key)
            if value:
                return value
        return None

    @property
    def available(self) -> bool:
        return bool(self.api_key or self.token or not self.config.get("token_url"))

    @property
    def native(self) -> bool:
        kernels = _kernels()
        return kernels is not None and hasattr(kernels, "remote_submit")

    def require_api_key(self) -> str:
        if not self.api_key:
            raise BackendError(
                f"API key required for {self.provider}; pass api_key= or set "
                f"{_ENV_KEYS.get(self.provider, (f'{self.provider.upper()}_API_KEY',))[0]}"
            )
        return self.api_key

    def token_value(self) -> str:
        if self.token is None:
            self.token = self._exchange_token()
        return self.token

    def _exchange_token(self) -> str:
        url = self.config.get("token_url")
        if not url:
            return self.require_api_key()
        fields = _expand(self.config.get("token_fields", {"api_key": "{api_key}"}), {
            "api_key": self.require_api_key(),
            **self.options,
        })
        style = self.config.get("token_style", "form")
        kernels = _kernels()
        if kernels is not None and hasattr(kernels, "remote_token"):
            return kernels.remote_token(url, json.dumps(fields), style, int(self.timeout))
        data = json.dumps(fields).encode() if style == "json" else urllib.parse.urlencode(fields).encode()
        content_type = "application/json" if style == "json" else "application/x-www-form-urlencoded"
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": content_type, "Accept": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            raise BackendError(f"token exchange failed: HTTP {error.code}") from error
        for key in ("access_token", "token", "id_token", "jwt"):
            if payload.get(key):
                return payload[key]
        raise BackendError(f"no token in token response from {self.provider}")

    def _headers(self) -> dict[str, str]:
        headers = {key: str(value) for key, value in self.config.get("headers", {}).items()}
        headers = _expand(headers, {"token": self.token_value(), **self.options})
        if self.auth_header:
            headers[self.auth_header] = f"{self.auth_scheme} {self.token_value()}".strip()
        return headers

    def _url(self, path: str) -> str:
        if path.startswith(("http://", "https://")):
            return path
        return f"{str(self.config.get('base_url', '')).rstrip('/')}/{path.lstrip('/')}"

    def request(self, method: str, path: str, payload: Any = None) -> Any:
        url = self._url(path)
        headers = self._headers()
        body = json.dumps(payload) if payload is not None else None
        kernels = _kernels()
        if kernels is not None and hasattr(kernels, "remote_request"):
            text = kernels.remote_request(method, url, json.dumps(headers), body or "", int(self.timeout))
            return json.loads(text) if text else None
        request = urllib.request.Request(url, data=body.encode() if body else None, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                text = response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            raise BackendError(
                f"{self.provider} HTTP {error.code}: {error.read().decode('utf-8', 'replace')}"
            ) from error
        return json.loads(text) if text else None

    def list_devices(self) -> Any:
        path = self.config.get("devices_path") or "/devices"
        return self.request("GET", path)

    def submit(self, qasm: str, backend: str | None = None, shots: int | None = None) -> str:
        mapping = {
            "qasm": qasm,
            "shots": int(shots or self.shots),
            "backend": backend or self.backend or "",
            "token": self.token_value(),
            **self.options,
        }
        payload = _expand(self.config.get("submit_payload", {}), mapping)
        response = self.request("POST", self.config.get("submit_path", "/jobs"), payload)
        for path in self.config.get("job_id_paths", ["id", "job_id"]):
            job_id = _get_path(response, path)
            if job_id:
                return str(job_id)
        raise BackendError(f"no job id in {self.provider} submit response: {response}")

    def job_status(self, job_id: str) -> Any:
        path = _expand(self.config.get("status_path", "/jobs/{job_id}"), {"job_id": job_id})
        return self.request("GET", path)

    def job_results(self, job_id: str) -> Any:
        path = _expand(self.config.get("results_path", "/jobs/{job_id}/results"), {"job_id": job_id})
        return self.request("GET", path)

    @staticmethod
    def _state(status: Any) -> str:
        for path in ("status", "state", "job_status", "data.status"):
            value = _get_path(status, path)
            if isinstance(value, str):
                return value.lower()
        return str(status).lower()

    def wait(self, job_id: str, poll_seconds: float | None = None, timeout: float | None = None) -> Any:
        deadline = time.monotonic() + (timeout if timeout is not None else self.max_wait)
        interval = poll_seconds if poll_seconds is not None else self.poll_seconds
        while time.monotonic() < deadline:
            status = self.job_status(job_id)
            state = self._state(status)
            if state in _DONE_STATES:
                return status
            if state in _FAILED_STATES:
                raise BackendError(f"{self.provider} job {job_id} failed: {status}")
            time.sleep(interval)
        raise TimeoutError(f"{self.provider} job {job_id} did not finish in {self.max_wait}s")

    def counts(self, results: Any, shots: int | None = None) -> dict[str, int]:
        kernels = _kernels()
        if kernels is not None and hasattr(kernels, "remote_parse_counts"):
            paths = self.config.get("sample_paths") or []
            pairs = kernels.remote_parse_counts(
                json.dumps(results), int(shots or self.shots), json.dumps(paths) if paths else ""
            )
            return {key: count for key, count in pairs}
        return counts_from_results(results, self.config.get("sample_paths"))

    def run(
        self,
        qasm_or_gates: Any,
        *,
        backend: str | None = None,
        shots: int | None = None,
        num_qubits: int | None = None,
        circuit_name: str = "quantar",
        poll_seconds: float | None = None,
        timeout: float | None = None,
    ) -> dict[str, int]:
        qasm = to_qasm(qasm_or_gates, num_qubits=num_qubits, circuit_name=circuit_name)
        shot_count = int(shots or self.shots)
        job_id = self.submit(qasm, backend=backend, shots=shot_count)
        self.wait(job_id, poll_seconds=poll_seconds, timeout=timeout)
        return self.counts(self.job_results(job_id), shots=shot_count)


def _qiskit_circuit(qasm: str) -> Any:
    """Load OpenQASM 3 with Qiskit (new and older APIs both supported)."""
    try:
        from qiskit.qasm3 import loads as load_qasm
    except ImportError:
        from qiskit import QuantumCircuit

        load_qasm = QuantumCircuit.from_qasm_str
    circuit = load_qasm(qasm)
    if circuit.num_clbits == 0:
        circuit.measure_all()
    return circuit


def _qiskit_counts(result: Any) -> dict[str, int]:
    """Read counts from Aer, Runtime primitives and plain backends."""
    if hasattr(result, "get_counts"):
        try:
            return {key.replace(" ", ""): int(value) for key, value in result.get_counts().items()}
        except (TypeError, AttributeError):
            pass
    counts: dict[str, int] = {}
    for entry in getattr(result, "results", [result]):
        data = getattr(entry, "data", None)
        if data is None and isinstance(entry, dict):
            data = entry.get("data", {})
        if data is None:
            continue
        for name in getattr(data, "__dict__", data if isinstance(data, dict) else {}):
            classical = data[name] if isinstance(data, dict) else getattr(data, name)
            if hasattr(classical, "get_counts"):
                for key, value in classical.get_counts().items():
                    key = key.replace(" ", "")
                    counts[key] = counts.get(key, 0) + int(value)
    return counts


class QiskitBackend(Backend):
    """Run circuits with Qiskit: local Aer/BasicSimulator or IBM Runtime.

    ``mode="local"`` (the default) uses ``qiskit-aer`` when installed.
    ``mode="ibm"`` submits through ``qiskit-ibm-runtime``'s Sampler primitive,
    which sends the circuit to a real IBM Quantum device (or an IBM simulator).
    """

    def __init__(
        self,
        backend: str | None = None,
        mode: str | None = None,
        api_key: str | None = None,
        service: Any = None,
        name: str = "qiskit",
        **options: Any,
    ) -> None:
        self.name = name
        self.backend = backend or os.environ.get("QISKIT_BACKEND", "aer_simulator")
        self.mode = (mode or os.environ.get("QUANTAR_QISKIT_MODE") or "").lower()
        if not self.mode:
            self.mode = "ibm" if self.backend.startswith("ibm_") else "local"
        self.api_key = api_key or os.environ.get("IBM_QUANTUM_API_KEY")
        self.service = service
        self.options = options

    @property
    def available(self) -> bool:
        try:
            import qiskit  # noqa: F401
        except Exception:
            return False
        if self.mode == "ibm":
            try:
                import qiskit_ibm_runtime  # noqa: F401
            except Exception:
                return False
        return True

    def list_devices(self) -> list[str]:
        if self.mode == "ibm":
            return [backend.name for backend in self._service().backends()]
        if self.backend != "aer_simulator":
            return [self.backend]
        try:
            from qiskit_aer import AerSimulator

            return list(AerSimulator().available_methods())
        except Exception:
            return ["aer_simulator", "basic_simulator"]

    def _service(self) -> Any:
        if self.service is None:
            from qiskit_ibm_runtime import QiskitRuntimeService

            kwargs = dict(self.options.get("service_options", {}))
            if self.api_key:
                kwargs["token"] = self.api_key
                kwargs.setdefault("channel", "ibm_cloud")
            self.service = QiskitRuntimeService(**kwargs)
        return self.service

    def submit(self, qasm: str, backend: str | None = None, shots: int = 1024) -> Any:
        """Submit a circuit and return the provider's job handle."""
        circuit = _qiskit_circuit(qasm)
        device_name = backend or self.backend
        if self.mode == "ibm":
            service = self._service()
            device = service.backend(device_name) if device_name else service.least_busy(operational=True)
            try:
                from qiskit_ibm_runtime.executor_sampler import Sampler as RuntimeSampler
            except ImportError:
                from qiskit_ibm_runtime import SamplerV2 as RuntimeSampler
            sampler = RuntimeSampler(mode=device)
            return sampler.run([circuit], shots=shots)
        from qiskit import transpile

        if device_name and device_name not in ("aer_simulator", "qasm_simulator", "basic_simulator"):
            raise BackendError(
                f"unknown local Qiskit backend {device_name!r}; use mode='ibm' for IBM devices"
            )
        try:
            if device_name == "basic_simulator":
                from qiskit.providers.basic_provider import BasicSimulator as Device
            else:
                from qiskit_aer import AerSimulator as Device
        except ImportError:
            from qiskit.providers.basic_provider import BasicSimulator as Device
        device = Device()
        return device.run(transpile(circuit, device), shots=shots)

    @staticmethod
    def result(job: Any) -> Any:
        return job.result()

    def counts(self, result: Any) -> dict[str, int]:
        return _qiskit_counts(result)

    def run(self, qasm_or_gates: Any, **kwargs: Any) -> dict[str, int]:
        qasm = to_qasm(
            qasm_or_gates,
            num_qubits=kwargs.pop("num_qubits", None),
            circuit_name=kwargs.pop("circuit_name", "quantar"),
        )
        shots = int(kwargs.pop("shots", 1024))
        backend = kwargs.pop("backend", None)
        job = self.submit(qasm, backend=backend, shots=shots)
        return self.counts(self.result(job))


class IBMBackend(QiskitBackend):
    """IBM Quantum through ``qiskit-ibm-runtime`` (one of many backends)."""

    def __init__(self, backend: str | None = None, api_key: str | None = None, **kwargs: Any) -> None:
        super().__init__(
            backend=backend or os.environ.get("IBM_QUANTUM_BACKEND", "ibm_brisbane"),
            mode="ibm",
            api_key=api_key,
            name="ibm",
            **kwargs,
        )


class PennyLaneBackend(Backend):
    """Execute OpenQASM 3 on a PennyLane device (local plugins or hardware)."""

    def __init__(
        self,
        device: str | None = None,
        wires: int | None = None,
        name: str = "pennylane",
        **options: Any,
    ) -> None:
        self.name = name
        self.device = device or os.environ.get("PENNYLANE_DEVICE", "default.qubit")
        self.wires = wires
        self.options = options

    @property
    def available(self) -> bool:
        try:
            import pennylane  # noqa: F401
        except Exception:
            return False
        return True

    def run(self, qasm_or_gates: Any, **kwargs: Any) -> dict[str, int]:
        num_qubits = kwargs.pop("num_qubits", None)
        qasm = to_qasm(qasm_or_gates, num_qubits=num_qubits, circuit_name=kwargs.pop("circuit_name", "quantar"))
        shots = int(kwargs.pop("shots", 1024))
        import pennylane as qml

        qfunc = qml.from_qasm3(qasm)
        wires = self.wires or num_qubits or kwargs.pop("wires", None)
        if wires is None:
            wires = _infer_qubit_count(qasm)
        device = qml.device(self.device, wires=wires, shots=shots, **self.options)
        node = qml.QNode(qfunc, device)
        samples = node()
        if hasattr(samples, "keys"):
            return {str(key).replace(" ", ""): int(value) for key, value in samples.items()}
        raise BackendError(f"PennyLane device {self.device!r} returned no measurement counts")


def _infer_qubit_count(qasm: str) -> int:
    import re

    declared = [int(match) for match in re.findall(r"qubit\[(\d+)\]", qasm)]
    if declared:
        return max(declared)
    return max(len(re.findall(r"\bqubit\s+\w+\s*;", qasm)), 1)


class QbraidBackend(Backend):
    """Submit OpenQASM 3 through qBraid to IonQ, IQM, Rigetti, AWS, etc."""

    def __init__(
        self,
        provider: str | None = None,
        device: str | None = None,
        api_key: str | None = None,
        name: str = "qbraid",
        **options: Any,
    ) -> None:
        self.name = name
        self.provider_name = (provider or os.environ.get("QBRAID_PROVIDER", "qbraid")).lower()
        self.device_name = device or os.environ.get("QBRAID_DEVICE", "simulator")
        self.api_key = api_key or os.environ.get("QBRAID_API_KEY")
        self.options = options
        self._device: Any = None

    @property
    def available(self) -> bool:
        try:
            import qbraid  # noqa: F401
        except Exception:
            return False
        return True

    def _get_device(self) -> Any:
        if self._device is None:
            from qbraid import runtime

            class_name = "".join(part.capitalize() for part in self.provider_name.split("_")) + "Provider"
            provider_cls = getattr(runtime, class_name, None) or getattr(runtime, "QbraidProvider")
            kwargs = dict(self.options.get("provider_options", {}))
            if self.api_key:
                kwargs["api_key"] = self.api_key
            try:
                provider = provider_cls(**kwargs)
            except TypeError:
                provider = provider_cls()
            self._device = provider.get_device(self.device_name)
        return self._device

    def list_devices(self) -> list[str]:
        from qbraid import runtime

        class_name = "".join(part.capitalize() for part in self.provider_name.split("_")) + "Provider"
        provider_cls = getattr(runtime, class_name, None) or getattr(runtime, "QbraidProvider")
        return [device.id for device in provider_cls().get_devices()]

    def submit(self, qasm: str, shots: int = 1024) -> Any:
        return self._get_device().run(qasm, shots=shots, **self.options.get("run_options", {}))

    @staticmethod
    def result(job: Any) -> Any:
        return job.result()

    def counts(self, result: Any) -> dict[str, int]:
        data = getattr(result, "data", result)
        if hasattr(data, "get_counts"):
            return {str(key).replace(" ", ""): int(value) for key, value in data.get_counts().items()}
        if isinstance(data, dict):
            return {str(key).replace(" ", ""): int(value) for key, value in data.items()}
        raise BackendError("qBraid result did not contain measurement counts")

    def run(self, qasm_or_gates: Any, **kwargs: Any) -> dict[str, int]:
        qasm = to_qasm(
            qasm_or_gates,
            num_qubits=kwargs.pop("num_qubits", None),
            circuit_name=kwargs.pop("circuit_name", "quantar"),
        )
        shots = int(kwargs.pop("shots", 1024))
        job = self.submit(qasm, shots=shots)
        return self.counts(self.result(job))


class BackendRegistry:
    """Registry and fallback runner for all available backends."""

    def __init__(self) -> None:
        self._backends: dict[str, Backend] = {}
        self._factories: dict[str, Callable[..., Backend]] = {
            "local": LocalBackend,
            "ibm": IBMBackend,
            "qiskit": QiskitBackend,
            "pennylane": PennyLaneBackend,
            "qbraid": QbraidBackend,
        }
        self._order: list[str] = []
        self.register(LocalBackend())
        self.register(QiskitBackend())
        self.register(PennyLaneBackend())
        self.register(QbraidBackend())
        self.register(IBMBackend())

    def register(self, backend: Backend, available_only: bool = False) -> Backend:
        if available_only and not backend.available:
            return backend
        self._backends[backend.name] = backend
        if backend.name not in self._order:
            self._order.append(backend.name)
        return backend

    def register_function(self, name: str, runner: Callable[..., dict[str, int]]) -> Backend:
        return self.register(FunctionBackend(name, runner))

    def register_factory(self, name: str, factory: Callable[..., Backend]) -> None:
        self._factories[name] = factory

    def unregister(self, name: str) -> None:
        self._backends.pop(name, None)
        if name in self._order:
            self._order.remove(name)

    def get(self, name: str, **kwargs: Any) -> Backend:
        if name in self._backends:
            return self._backends[name]
        factory = self._factories.get(name)
        if factory is None and name in PRESETS:
            factory = lambda **kw: RemoteBackend(provider=name, name=name, **kw)
        if factory is None:
            raise BackendError(
                f"unknown backend {name!r}; known backends: {', '.join(self.list()) or '(none)'}"
            )
        backend = factory(**kwargs)
        return self.register(backend)

    def create_remote(self, name: str, **kwargs: Any) -> Backend:
        """Create a REST backend from a preset name or a full configuration."""
        factory = lambda **kw: RemoteBackend(provider=name, name=name, **kw)
        self._factories.setdefault(name, factory)
        return self.get(name, **kwargs)

    def list(self) -> list[str]:
        """All known backends, including ones that need credentials or extras."""
        return list(self._order)

    def list_available(self) -> list[str]:
        """Backends that can run right now."""
        return [name for name in self._order if self.get(name).available]

    def run(
        self,
        qasm_or_gates: Any,
        *,
        backend: str | None = None,
        fallbacks: bool = True,
        **kwargs: Any,
    ) -> dict[str, int]:
        """Run on one backend, optionally falling back to the next available one."""
        target = backend or os.environ.get("QUANTAR_REMOTE_BACKEND")
        names = [target] if target else list(self._order)
        errors: list[str] = []
        for name in names:
            if not name:
                continue
            try:
                candidate = self.get(name, **kwargs)
                if not candidate.available:
                    errors.append(f"{name}: not available")
                    continue
                return candidate.run(qasm_or_gates, **kwargs)
            except (BackendError, RuntimeError, ImportError) as error:
                errors.append(f"{name}: {error}")
                if not fallbacks:
                    break
        raise BackendError("no backend could run the circuit: " + "; ".join(errors))


registry = BackendRegistry()
register_backend = registry.register
list_backends = registry.list
list_available_backends = registry.list_available
get_backend = registry.get
run_remote = registry.run


__all__ = [
    "Backend", "BackendError", "BackendRegistry", "FunctionBackend", "IBMBackend",
    "LocalBackend", "QiskitBackend", "PennyLaneBackend", "QbraidBackend",
    "RemoteBackend", "PRESETS", "counts_from_results",
    "get_backend", "list_backends", "list_available_backends", "register_backend",
    "register_preset", "registry", "run_remote", "to_qasm",
]
