# Quantum_Laya 
# Laya - Non-Autoregressive Decision Model 
# Laya (Convai Innovations) is an open decision model 



# ============================================================
# Quantum_Laya_V1.py
#
# Quantum Laya V1
#
# Non-Autoregressive Decision Model
# Specialized Quantum Experts
# Coherent Expert Routing
# Temperature Calibration
# Exact Cardinality Distribution
# Mixed Integer MAP Optimization
#
# LOTO 7/39
#
# Python 3.11.13
# Qiskit 1.4.4
# SciPy 1.9+
# Apple M1 Pro - 16 GB RAM
#
# Lokalna kvantna simulacija.
#
# Svaki CSV se obradjuje zasebno.
# Redosled: od najstarijeg do najnovijeg kola.
#
# Inspiracija:
#
# Laya - Non-Autoregressive Decision Model
# Expert Specialization
# Temperature Calibration
#
# Ovo je samostalna numericka adaptacija.
# Ne koristi tekstualni klasifikator iz Laye.
# ============================================================

import random
import csv
import math

from pathlib import Path
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from scipy.optimize import minimize_scalar
from scipy.optimize import milp
from scipy.optimize import Bounds
from scipy.optimize import LinearConstraint

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


random.seed(39)
np.random.seed(39)


# ============================================================
# 1. KONFIGURACIJA
# ============================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_2990.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_plus_1746.csv"),
)



N = 39
K = 7

GROUP_SIZE = 3
GROUP_COUNT = N // GROUP_SIZE

LOCAL_STATES = 1 << GROUP_SIZE

EXPERTS = 4

MAX_RUN = 4

TRAIN_RATIO = 0.60
ROUTING_RATIO = 0.10
CALIBRATION_RATIO = 0.15

DETAILS = False

EPS = 1.0e-12
TOL = 1.0e-9

# Empirijsko objedinjavanje retkih konteksta.

POOLING_GRID = (
    16.0,
    64.0,
    256.0,
)

# Kandidati za koherentno kombinovanje eksperata.
#
# Redosled:
# E0 = zajednicka istorijska struktura
# E1 = poslednje kolo
# E2 = pretposlednje kolo
# E3 = promena prethodna dva kola
#
# Ove vrednosti predstavljaju relativne amplitude.

ROUTING_GRID = (
    (1.00, 1.00, 1.00, 1.00),
    (1.00, 2.00, 1.00, 1.00),
    (1.00, 1.00, 2.00, 1.00),
    (1.00, 1.00, 1.00, 2.00),
    (1.00, 2.00, 1.50, 1.50),
    (2.00, 1.00, 1.00, 1.00),
    (1.00, 3.00, 2.00, 2.00),
)

TEMPERATURE_MIN = 0.50
TEMPERATURE_MAX = 5.00

# Binarne konfiguracije lokalnih trojki.

LOCAL_BITS = (
    (
        np.arange(
            LOCAL_STATES,
            dtype=np.int64
        )[:, None]
        >>
        np.arange(
            GROUP_SIZE,
            dtype=np.int64
        )[None, :]
    )
    &
    1
).astype(np.int8)

LOCAL_COUNTS = LOCAL_BITS.sum(
    axis=1
).astype(np.int64)

BIT_POWERS = np.asarray(
    [1, 2, 4],
    dtype=np.int64
)


# ============================================================
# 2. STRUKTURE PODATAKA
# ============================================================

@dataclass(frozen=True)
class Parameters:

    pooling: float
    routing: tuple
    temperature: float


@dataclass
class ExpertModel:

    groups: np.ndarray
    expert_tables: np.ndarray


@dataclass
class QuantumModel:

    groups: np.ndarray
    joint_tables: np.ndarray
    parameters: Parameters


@dataclass
class Result:

    filename: str
    parameters: Parameters
    validation_nll: float
    calibration_nll: float
    test_nll: float
    uncalibrated_test_nll: float
    prediction: tuple
    log_probability: float
    marginals: np.ndarray
    groups: np.ndarray


# ============================================================
# 3. UCITAVANJE CSV-a
# ============================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as handle:

        sample = handle.read(8192)

        handle.seek(0)

        try:

            dialect = csv.Sniffer().sniff(
                sample,
                delimiters=",;\t|"
            )

            reader = csv.reader(
                handle,
                dialect
            )

        except csv.Error:

            reader = csv.reader(
                handle,
                delimiter=","
            )

        for line_number, row in enumerate(
            reader,
            start=1
        ):

            if not row:
                continue

            if all(not item.strip() for item in row):
                continue

            if len(row) == 1:

                row = row[0].strip().split()

            if len(row) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekivano 7 brojeva, dobijeno {len(row)}."
                )

            values = []

            try:

                for item in row:

                    value = float(item.strip())

                    if not math.isfinite(value):
                        raise ValueError

                    if not value.is_integer():
                        raise ValueError

                    values.append(int(value))

            except ValueError as exc:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravna numericka vrednost."
                ) from exc

            if len(set(values)) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "ponovljen broj."
                )

            if min(values) < 1 or max(values) > N:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj izvan opsega 1-39."
                )

            rows.append(sorted(values))

    if len(rows) < 150:

        raise ValueError(
            f"{path.name}: premalo istorijskih kola."
        )

    return np.asarray(
        rows,
        dtype=np.int16
    )


def encode_draws(draws):

    states = np.zeros(
        (len(draws), N),
        dtype=np.int8
    )

    states[
        np.arange(len(draws))[:, None],
        draws - 1
    ] = 1

    if not np.all(
        states.sum(axis=1) == K
    ):

        raise ArithmeticError(
            "Neispravno kodiranje kombinacija."
        )

    return states


# ============================================================
# 4. HRONOLOSKA PODELA
#
# 60% ucenje eksperata
# 10% izbor ekspertnih amplituda
# 15% temperaturna kalibracija
# 15% nezavisni test
#
# Zavrsni model koristi kompletnu istoriju.
# ============================================================

def chronological_split(length):

    train_end = int(
        length * TRAIN_RATIO
    )

    routing_end = int(
        length *
        (TRAIN_RATIO + ROUTING_RATIO)
    )

    calibration_end = int(
        length *
        (
            TRAIN_RATIO
            +
            ROUTING_RATIO
            +
            CALIBRATION_RATIO
        )
    )

    if not (
        3 < train_end
        < routing_end
        < calibration_end
        < length
    ):

        raise ValueError(
            "Neispravna hronoloska podela."
        )

    return (
        train_end,
        routing_end,
        calibration_end
    )


# ============================================================
# 5. VREMENSKA MEDJUSOBNA INFORMACIJA
#
# I(X_i(t), X_j(t+1))
#
# Koristi se za otkrivanje grupa brojeva koje
# imaju medjusobne vremenske zavisnosti.
#
# Trojke se uce iz podataka.
# Ne koriste se unapred definisane numericke zone.
# ============================================================

def temporal_mutual_information(history):

    previous = history[:-1].astype(
        np.float64
    )

    following = history[1:].astype(
        np.float64
    )

    count = len(previous)

    px = previous.mean(
        axis=0
    )[:, None]

    py = following.mean(
        axis=0
    )[None, :]

    p11 = (
        previous.T @ following
    ) / count

    p10 = px - p11
    p01 = py - p11

    p00 = (
        1.0 - px - py + p11
    )

    result = np.zeros(
        (N, N),
        dtype=np.float64
    )

    cases = (
        (p11, px * py),
        (p10, px * (1.0 - py)),
        (p01, (1.0 - px) * py),
        (
            p00,
            (1.0 - px) * (1.0 - py)
        ),
    )

    for observed, expected in cases:

        observed = np.maximum(
            observed,
            0.0
        )

        active = (
            (observed > 0.0)
            &
            (expected > 0.0)
        )

        result[active] += (
            observed[active]
            *
            np.log(
                observed[active]
                /
                expected[active]
            )
        )

    result = np.maximum(
        result,
        0.0
    )

    symmetric = 0.5 * (
        result + result.T
    )

    np.fill_diagonal(
        symmetric,
        0.0
    )

    if not np.all(np.isfinite(symmetric)):

        raise ArithmeticError(
            "Neispravna vremenska informacija."
        )

    return symmetric


# ============================================================
# 6. UCENJE GRUPA EKSPERATA
#
# Svaka trojka dobija zbir tri medjusobne
# vremenske povezanosti.
#
# Deterministicki se biraju disjunktne trojke.
#
# Nakon izbora sledi lokalno poboljsanje
# zamenom elemenata izmedju grupa.
# ============================================================

def group_score(group, information):

    a, b, c = group

    return float(
        information[a, b]
        +
        information[a, c]
        +
        information[b, c]
    )


def learn_groups(history):

    information = temporal_mutual_information(
        history
    )

    available = set(
        range(N)
    )

    groups = []

    while available:

        best_group = None
        best_score = -math.inf

        for candidate in combinations(
            sorted(available),
            GROUP_SIZE
        ):

            score = group_score(
                candidate,
                information
            )

            if score > best_score:

                best_score = score
                best_group = candidate

        if best_group is None:

            raise ArithmeticError(
                "Nije moguce formirati grupu eksperata."
            )

        groups.append(
            list(best_group)
        )

        available.difference_update(
            best_group
        )

    # Lokalna optimizacija grupisanja.

    for _ in range(30):

        best_gain = 1.0e-14
        best_swap = None

        for first in range(len(groups)):

            for second in range(
                first + 1,
                len(groups)
            ):

                original = (
                    group_score(
                        groups[first],
                        information
                    )
                    +
                    group_score(
                        groups[second],
                        information
                    )
                )

                for i in range(GROUP_SIZE):

                    for j in range(GROUP_SIZE):

                        a = groups[first].copy()
                        b = groups[second].copy()

                        a[i], b[j] = b[j], a[i]

                        changed = (
                            group_score(a, information)
                            +
                            group_score(b, information)
                        )

                        gain = changed - original

                        if gain > best_gain:

                            best_gain = gain

                            best_swap = (
                                first,
                                second,
                                i,
                                j
                            )

        if best_swap is None:
            break

        first, second, i, j = best_swap

        groups[first][i], groups[second][j] = (
            groups[second][j],
            groups[first][i]
        )

    groups = np.asarray(
        sorted(
            tuple(sorted(group))
            for group in groups
        ),
        dtype=np.int64
    )

    if groups.shape != (
        GROUP_COUNT,
        GROUP_SIZE
    ):

        raise ArithmeticError(
            "Neispravan oblik ekspertnih grupa."
        )

    if not np.array_equal(
        np.sort(groups.ravel()),
        np.arange(N)
    ):

        raise ArithmeticError(
            "Ekspertne grupe ne pokrivaju svih 39 brojeva."
        )

    return groups


# ============================================================
# 7. LOKALNO KODIRANJE KOMBINACIJA
#
# Svaka naucena trojka ima osam mogucih ishoda:
#
# 000
# 001
# 010
# 011
# 100
# 101
# 110
# 111
#
# Ishodi se obradjuju istovremeno.
# ============================================================

def encode_groups(
    states,
    groups
):

    local = states[
        :,
        groups
    ].astype(np.int64)

    encoded = (
        local @ BIT_POWERS
    )

    if (
        np.min(encoded) < 0
        or np.max(encoded) >= LOCAL_STATES
    ):

        raise ArithmeticError(
            "Neispravno lokalno kodiranje."
        )

    return encoded


# ============================================================
# 8. EMPIRIJSKA OSNOVNA RASPODELA TROJKE
#
# Empirijsko objedinjavanje koristi raspodelu
# dobijenu iz marginalnih verovatnoca treninga.
#
# Nevidjene konfiguracije dobijaju podrsku
# iz naucenih lokalnih marginalnih odnosa.
# ============================================================

def empirical_local_base(
    local_history
):

    histogram = np.bincount(
        local_history,
        minlength=LOCAL_STATES
    ).astype(np.float64)

    bits = LOCAL_BITS[
        local_history
    ].astype(np.float64)

    probabilities = bits.mean(
        axis=0
    )

    probabilities = np.clip(
        probabilities,
        EPS,
        1.0 - EPS
    )

    independent = np.prod(
        np.where(
            LOCAL_BITS == 1,
            probabilities[None, :],
            1.0 - probabilities[None, :]
        ),
        axis=1
    )

    independent /= independent.sum()

    strength = 16.0

    base = (
        histogram
        +
        strength * independent
    )

    base /= base.sum()

    return base


# ============================================================
# 9. CETIRI SPECIJALIZOVANA EKSPERTA
#
# E0:
# direktna raspodela lokalne konfiguracije.
#
# E1:
# raspodela XOR promene u odnosu na poslednje kolo.
#
# E2:
# raspodela XOR promene u odnosu na pretposlednje kolo.
#
# E3:
# raspodela promene u odnosu na XOR prethodna dva kola.
#
# Eksperti uce razlicite uslovne raspodele.
# Kvantno kolo ih prevodi u zajednicki izlazni prostor.
# ============================================================

def conditional_change_table(
    contexts,
    outcomes,
    base,
    pooling
):

    table = np.empty(
        (
            LOCAL_STATES,
            LOCAL_STATES
        ),
        dtype=np.float64
    )

    local_states = np.arange(
        LOCAL_STATES,
        dtype=np.int64
    )

    for context in range(
        LOCAL_STATES
    ):

        mask = (
            contexts == context
        )

        changes = (
            outcomes[mask]
            ^
            context
        )

        histogram = np.bincount(
            changes,
            minlength=LOCAL_STATES
        ).astype(np.float64)

        # Prevod osnovne raspodele u prostor promena.

        prior = base[
            local_states ^ context
        ]

        distribution = (
            histogram
            +
            pooling * prior
        )

        distribution /= distribution.sum()

        table[context] = distribution

    return table


def learn_experts(
    history,
    groups,
    pooling
):

    encoded = encode_groups(
        history,
        groups
    )

    tables = np.empty(
        (
            len(groups),
            EXPERTS,
            LOCAL_STATES,
            LOCAL_STATES
        ),
        dtype=np.float64
    )

    for group_index in range(
        len(groups)
    ):

        local = encoded[
            :,
            group_index
        ]

        # E0 koristi sve poznate naslednike.

        base = empirical_local_base(
            local[1:]
        )

        tables[
            group_index,
            0
        ] = np.broadcast_to(
            base,
            (
                LOCAL_STATES,
                LOCAL_STATES
            )
        )

        # E1 koristi sve jednokoracne prelaze.

        tables[
            group_index,
            1
        ] = conditional_change_table(
            local[:-1],
            local[1:],
            base,
            pooling
        )

        # E2 koristi sve raspolozive prelaze
        # sa vremenskim pomakom dva.

        tables[
            group_index,
            2
        ] = conditional_change_table(
            local[:-2],
            local[2:],
            base,
            pooling
        )

        # E3 koristi promenu poslednja dva kola.

        temporal_change = (
            local[1:-1]
            ^
            local[:-2]
        )

        tables[
            group_index,
            3
        ] = conditional_change_table(
            temporal_change,
            local[2:],
            base,
            pooling
        )

    if np.any(tables <= 0.0):

        raise ArithmeticError(
            "Ekspertna raspodela nema punu podrsku."
        )

    if not np.allclose(
        tables.sum(axis=3),
        1.0,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Ekspertne raspodele nisu normalizovane."
        )

    return ExpertModel(
        groups=groups,
        expert_tables=tables
    )


# ============================================================
# 10. QISKIT ARHITEKTURA
#
# Ukupno 11 qubita.
#
# q0-q1   = ekspert
# q2-q4   = lokalni ishod ili promena
# q5-q7   = poslednje kolo
# q8-q10  = pretposlednje kolo
#
# Eksperti:
#
# |00> = E0
# |01> = E1
# |10> = E2
# |11> = E3
#
# Kontrolisane Toffoli operacije prevode
# naucene promene u prostor stvarnih ishoda.
#
# E0: y
# E1: delta XOR poslednje
# E2: delta XOR pretposlednje
# E3: delta XOR poslednje XOR pretposlednje
# ============================================================

def build_quantum_expert_circuit(
    routing
):

    weights = np.asarray(
        routing,
        dtype=np.float64
    )

    if weights.shape != (EXPERTS,):

        raise ValueError(
            "Potrebne su cetiri ekspertne amplitude."
        )

    if np.any(weights < 0.0):

        raise ValueError(
            "Negativna ekspertna amplituda."
        )

    norm = float(
        np.linalg.norm(weights)
    )

    if norm <= 0.0:

        raise ValueError(
            "Nulta ekspertna amplituda."
        )

    weights = weights / norm

    circuit = QuantumCircuit(11)

    # Prevod promena u zajednicki prostor ishoda.

    for bit in range(GROUP_SIZE):

        circuit.ccx(
            0,
            5 + bit,
            2 + bit
        )

        circuit.ccx(
            1,
            8 + bit,
            2 + bit
        )

    # Prvi nivo koherentnog kombinovanja eksperata.

    angle_zero = 2.0 * math.atan2(
        float(weights[1]),
        float(weights[0])
    )

    angle_one = 2.0 * math.atan2(
        float(weights[3]),
        float(weights[2])
    )

    circuit.ry(
        -angle_zero,
        0
    )

    circuit.cry(
        angle_zero - angle_one,
        1,
        0
    )

    # Drugi nivo koherentnog kombinovanja.

    left_norm = math.hypot(
        float(weights[0]),
        float(weights[1])
    )

    right_norm = math.hypot(
        float(weights[2]),
        float(weights[3])
    )

    root_angle = 2.0 * math.atan2(
        right_norm,
        left_norm
    )

    circuit.ry(
        -root_angle,
        1
    )

    return circuit


# ============================================================
# 11. PRIPREMA ZAJEDNICKIH KVANTNIH AMPLITUDA
#
# Istovremeno se pripremaju svi konteksti:
#
# 8 poslednjih konfiguracija
# 8 pretposlednjih konfiguracija
# 8 lokalnih ishoda
# 4 eksperta
#
# 8 * 8 * 8 * 4 = 2048 amplituda
#
# Svaki kontekst ima istu pomocnu masu pri
# paralelnom racunanju.
#
# Ta pomocna masa se uklanja uslovnom normalizacijom.
# ============================================================

def prepare_expert_state(
    expert_tables
):

    amplitudes = np.empty(
        (
            LOCAL_STATES,
            LOCAL_STATES,
            LOCAL_STATES,
            EXPERTS
        ),
        dtype=np.complex128
    )

    for earlier in range(
        LOCAL_STATES
    ):

        for latest in range(
            LOCAL_STATES
        ):

            change = (
                latest ^ earlier
            )

            amplitudes[
                earlier,
                latest,
                :,
                0
            ] = np.sqrt(
                expert_tables[
                    0,
                    0
                ]
            )

            amplitudes[
                earlier,
                latest,
                :,
                1
            ] = np.sqrt(
                expert_tables[
                    1,
                    latest
                ]
            )

            amplitudes[
                earlier,
                latest,
                :,
                2
            ] = np.sqrt(
                expert_tables[
                    2,
                    earlier
                ]
            )

            amplitudes[
                earlier,
                latest,
                :,
                3
            ] = np.sqrt(
                expert_tables[
                    3,
                    change
                ]
            )

    amplitudes /= math.sqrt(
        LOCAL_STATES
        *
        LOCAL_STATES
        *
        EXPERTS
    )

    norm = float(
        np.linalg.norm(
            amplitudes.ravel()
        )
    )

    if not math.isclose(
        norm,
        1.0,
        abs_tol=TOL,
        rel_tol=0.0
    ):

        raise ArithmeticError(
            "Pocetno ekspertno stanje nije normalizovano."
        )

    return Statevector(
        amplitudes.ravel()
    )


# ============================================================
# 12. DIREKTNO QISKIT EKSPERTNO ZAKLJUCIVANJE
#
# Selektuje se izlaz |00> registra eksperata.
#
# Pre Bornovog pravila sabiraju se ekspertne amplitude.
#
# Posledica je interferentna raspodela lokalnih ishoda.
#
# Ovaj rezultat direktno ulazi u prediktivni model.
# ============================================================

def quantum_expert_distribution(
    expert_tables,
    circuit
):

    initial = prepare_expert_state(
        expert_tables
    )

    evolved = initial.evolve(
        circuit
    )

    amplitudes = np.asarray(
        evolved.data,
        dtype=np.complex128
    ).reshape(
        LOCAL_STATES,
        LOCAL_STATES,
        LOCAL_STATES,
        EXPERTS
    )

    accepted = amplitudes[
        :,
        :,
        :,
        0
    ]

    probabilities = (
        np.abs(accepted) ** 2
    )

    totals = probabilities.sum(
        axis=2,
        keepdims=True
    )

    if np.any(totals <= EPS):

        raise ArithmeticError(
            "Nulta masa ekspertne postselekcije."
        )

    probabilities /= totals

    if not np.all(np.isfinite(probabilities)):

        raise ArithmeticError(
            "Neispravna Quantum ekspertna raspodela."
        )

    if np.any(probabilities <= 0.0):

        raise ArithmeticError(
            "Quantum ekspertna raspodela nema punu podrsku."
        )

    if not np.allclose(
        probabilities.sum(axis=2),
        1.0,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Quantum ekspertna raspodela nije normalizovana."
        )

    return probabilities


def compile_quantum_experts(
    expert_model,
    routing
):

    circuit = build_quantum_expert_circuit(
        routing
    )

    joint = np.empty(
        (
            len(expert_model.groups),
            LOCAL_STATES,
            LOCAL_STATES,
            LOCAL_STATES
        ),
        dtype=np.float64
    )

    for group_index in range(
        len(expert_model.groups)
    ):

        joint[group_index] = (
            quantum_expert_distribution(
                expert_model.expert_tables[
                    group_index
                ],
                circuit
            )
        )

    return joint


# ============================================================
# 13. NEAUTOREGRESIVNA PREDIKCIJA
#
# Svi eksperti dobijaju iste poznate vremenske uslove.
#
# Nijedna izlazna grupa ne koristi predikciju
# neke prethodne izlazne grupe.
#
# Sve lokalne raspodele formiraju se istovremeno.
# ============================================================

def select_quantum_outputs(
    joint_tables,
    latest,
    earlier
):

    latest = np.asarray(
        latest,
        dtype=np.int64
    )

    earlier = np.asarray(
        earlier,
        dtype=np.int64
    )

    if latest.shape != earlier.shape:

        raise ValueError(
            "Neuskadjeni istorijski konteksti."
        )

    groups = np.arange(
        joint_tables.shape[0],
        dtype=np.int64
    )

    probabilities = joint_tables[
        groups[None, :],
        earlier,
        latest,
        :
    ]

    if np.any(probabilities <= 0.0):

        raise ArithmeticError(
            "Izlazna raspodela sadrzi nultu masu."
        )

    return probabilities


# ============================================================
# 14. KOMBINATORNA KOREKCIJA LOKALNIH ISHODA
#
# Za konkretnu trojku sa c izabranih elemenata
# postoji C(36,7-c) mogucih dopuna.
#
# Empirijske lokalne raspodele vec sadrze
# ovaj efekat fiksne kardinalnosti.
#
# Pre globalnog uslovljavanja uklanja se
# referentna kombinatorna multipliciranost.
#
# Ovo je korekcija osnovne mere.
# ============================================================

def reference_log_measure(
    width=N,
    selected=K
):

    values = []

    for count in LOCAL_COUNTS:

        remaining = (
            selected - int(count)
        )

        outside = (
            width - GROUP_SIZE
        )

        if not 0 <= remaining <= outside:

            raise ValueError(
                "Neispravna referentna kardinalnost."
            )

        values.append(
            math.log(
                math.comb(
                    outside,
                    remaining
                )
            )
        )

    return np.asarray(
        values,
        dtype=np.float64
    )


REFERENCE_LOG = reference_log_measure()


def quantum_logits(probabilities):

    if np.any(probabilities <= 0.0):

        raise ArithmeticError(
            "Logaritam zahteva pozitivne verovatnoce."
        )

    logits = (
        np.log(probabilities)
        -
        REFERENCE_LOG
    )

    # Uklanjanje lokalne aditivne konstante.
    # Ne menja uslovnu raspodelu sedmorki.

    logits -= logits.max(
        axis=-1,
        keepdims=True
    )

    return logits


# ============================================================
# 15. TEMPERATURNA KALIBRACIJA
#
# Za celu kombinaciju S:
#
# score(S) = suma_g logits_g(S_g)
#
# P_T(S) = exp(score(S)/T) / Z_T
#
# T se uci iz hronoloski izdvojene kalibracije.
#
# Temperatura menja koncentraciju zajednicke raspodele.
# Pozitivna zajednicka temperatura cuva MAP redosled.
# ============================================================

def temperature_factors(
    logits,
    temperature
):

    if temperature <= 0.0:

        raise ValueError(
            "Temperatura mora biti pozitivna."
        )

    scaled = (
        logits / temperature
    )

    scaled -= scaled.max(
        axis=-1,
        keepdims=True
    )

    factors = np.exp(
        scaled
    )

    if not np.all(np.isfinite(factors)):

        raise ArithmeticError(
            "Neispravni temperaturni faktori."
        )

    if np.any(factors <= 0.0):

        raise ArithmeticError(
            "Temperaturni faktori nisu pozitivni."
        )

    return factors


# ============================================================
# 16. EGZAKTNA NORMALIZACIJA CELE SEDMORKE
#
# Za svaku grupu:
#
# G_g(z) = suma_s factor_g(s) z^|s|
#
# Z7 = koeficijent uz z^7 u proizvodu G_g(z).
#
# Ovo daje tacnu normalizaciju svih kombinacija
# sa sedam razlicitih brojeva.
# ============================================================

def cardinality_partition(
    factors,
    selected=K
):

    batch, groups, local_states = (
        factors.shape
    )

    if local_states != LOCAL_STATES:

        raise ValueError(
            "Neispravan broj lokalnih ishoda."
        )

    polynomial = np.zeros(
        (
            batch,
            selected + 1
        ),
        dtype=np.float64
    )

    polynomial[:, 0] = 1.0

    for group in range(groups):

        coefficients = np.zeros(
            (
                batch,
                GROUP_SIZE + 1
            ),
            dtype=np.float64
        )

        for count in range(
            GROUP_SIZE + 1
        ):

            mask = (
                LOCAL_COUNTS == count
            )

            coefficients[:, count] = (
                factors[:, group, :][:, mask]
                .sum(axis=1)
            )

        updated = np.zeros_like(
            polynomial
        )

        for count in range(
            min(GROUP_SIZE, selected) + 1
        ):

            updated[:, count:] += (
                polynomial[
                    :,
                    :selected + 1 - count
                ]
                *
                coefficients[
                    :,
                    count,
                    None
                ]
            )

        polynomial = updated

    partition = polynomial[
        :,
        selected
    ]

    if np.any(partition <= 0.0):

        raise ArithmeticError(
            "Nulta particiona funkcija."
        )

    if not np.all(np.isfinite(partition)):

        raise ArithmeticError(
            "Neispravna particiona funkcija."
        )

    return partition


# ============================================================
# 17. VEROVATNOCA STVARNIH SEDMORKI
# ============================================================

def observed_log_probabilities(
    logits,
    actual,
    temperature,
    selected=K
):

    factors = temperature_factors(
        logits,
        temperature
    )

    if actual.shape != factors.shape[:2]:

        raise ValueError(
            "Neispravna dimenzija ciljnih kombinacija."
        )

    if not np.all(
        LOCAL_COUNTS[actual].sum(axis=1)
        ==
        selected
    ):

        raise ArithmeticError(
            "Ciljna kombinacija ima pogresnu kardinalnost."
        )

    chosen = np.take_along_axis(
        factors,
        actual[:, :, None],
        axis=2
    )[:, :, 0]

    log_score = np.log(
        chosen
    ).sum(axis=1)

    partition = cardinality_partition(
        factors,
        selected
    )

    log_probability = (
        log_score
        -
        np.log(partition)
    )

    if not np.all(
        np.isfinite(log_probability)
    ):

        raise ArithmeticError(
            "Neispravna log-verovatnoca."
        )

    if np.any(log_probability > TOL):

        raise ArithmeticError(
            "Verovatnoca kombinacije je veca od 1."
        )

    return log_probability


def negative_log_likelihood(
    logits,
    actual,
    temperature
):

    return float(
        -np.mean(
            observed_log_probabilities(
                logits,
                actual,
                temperature
            )
        )
    )


# ============================================================
# 18. PRIPREMA HRONOLOSKOG INTERVALA
# ============================================================

def interval_inputs(
    encoded,
    start,
    end
):

    if not 2 <= start < end <= len(encoded):

        raise ValueError(
            "Neispravan vremenski interval."
        )

    latest = encoded[
        start - 1:
        end - 1
    ]

    earlier = encoded[
        start - 2:
        end - 2
    ]

    actual = encoded[
        start:end
    ]

    return latest, earlier, actual


def interval_logits(
    joint_tables,
    encoded,
    start,
    end
):

    latest, earlier, actual = (
        interval_inputs(
            encoded,
            start,
            end
        )
    )

    probabilities = select_quantum_outputs(
        joint_tables,
        latest,
        earlier
    )

    logits = quantum_logits(
        probabilities
    )

    return logits, actual


# ============================================================
# 19. HRONOLOSKI IZBOR EKSPERTNIH AMPLITUDA
#
# Struktura grupa i eksperti uce se samo
# na pocetnom treningu.
#
# Sledeci interval bira pooling i koherentne
# ekspertne amplitude.
#
# Temperatura je tokom izbora jednaka 1.
# ============================================================

def select_expert_configuration(
    states,
    train_end,
    routing_end
):

    history = states[:train_end]

    groups = learn_groups(
        history
    )

    encoded = encode_groups(
        states,
        groups
    )

    best_loss = math.inf
    best_pooling = None
    best_routing = None
    best_tables = None

    for pooling in POOLING_GRID:

        experts = learn_experts(
            history,
            groups,
            pooling
        )

        for routing in ROUTING_GRID:

            joint = compile_quantum_experts(
                experts,
                routing
            )

            logits, actual = interval_logits(
                joint,
                encoded,
                train_end,
                routing_end
            )

            loss = negative_log_likelihood(
                logits,
                actual,
                temperature=1.0
            )

            if DETAILS:

                print(
                    f"Pooling {pooling:.1f} | "
                    f"Eksperti {routing} | "
                    f"NLL {loss:.8f}"
                )

            if loss < best_loss:

                best_loss = loss

                best_pooling = float(
                    pooling
                )

                best_routing = tuple(
                    routing
                )

                best_tables = joint.copy()

    if best_tables is None:

        raise ArithmeticError(
            "Nije pronadjena ekspertna konfiguracija."
        )

    return (
        best_pooling,
        best_routing,
        best_loss,
        groups,
        encoded,
        best_tables
    )


# ============================================================
# 20. LAYA TEMPERATURE REFIT
#
# Temperatura se procenjuje na posebnom
# hronoloskom intervalu.
#
# Minimizuje se NLL kompletne sedmorke.
#
# Test se ne koristi za kalibraciju.
# ============================================================

def fit_temperature(
    logits,
    actual
):

    def objective(log_temperature):

        temperature = math.exp(
            float(log_temperature)
        )

        return negative_log_likelihood(
            logits,
            actual,
            temperature
        )

    result = minimize_scalar(
        objective,
        bounds=(
            math.log(TEMPERATURE_MIN),
            math.log(TEMPERATURE_MAX)
        ),
        method="bounded",
        options={
            "xatol": 1.0e-7,
            "maxiter": 100,
        }
    )

    if not result.success:

        raise ArithmeticError(
            "Temperaturna kalibracija nije konvergirala."
        )

    candidates = (
        1.0,
        TEMPERATURE_MIN,
        TEMPERATURE_MAX,
        math.exp(float(result.x))
    )

    best_temperature = None
    best_loss = math.inf

    for temperature in candidates:

        loss = negative_log_likelihood(
            logits,
            actual,
            temperature
        )

        if loss < best_loss:

            best_loss = loss
            best_temperature = temperature

    if best_temperature is None:

        raise ArithmeticError(
            "Nije pronadjena temperatura."
        )

    return (
        float(best_temperature),
        float(best_loss)
    )


# ============================================================
# 21. NEZAVISNI TEST
#
# Isti eksperti i ista kalibracija koriste se
# tokom celog test intervala.
#
# Prikazuje se doprinos temperaturne kalibracije.
# ============================================================

def evaluate_test(
    joint_tables,
    encoded,
    calibration_end,
    temperature
):

    logits, actual = interval_logits(
        joint_tables,
        encoded,
        calibration_end,
        len(encoded)
    )

    calibrated = negative_log_likelihood(
        logits,
        actual,
        temperature
    )

    uncalibrated = negative_log_likelihood(
        logits,
        actual,
        temperature=1.0
    )

    return calibrated, uncalibrated


# ============================================================
# 22. EGZAKTNI CELOBROJNI MAP DEKODER
#
# Za svaku grupu g i konfiguraciju s:
#
# x_gs pripada {0,1}
#
# Ogranicenja:
#
# 1. Jedna konfiguracija po grupi.
# 2. Ukupno tacno sedam brojeva.
# 3. Najvise cetiri uzastopna broja.
#
# Cilj:
#
# maksimum suma_gs x_gs log(factor_gs)
#
# Resava se kao mesoviti celobrojni linearni problem.
#
# Svih 39 brojeva imaju istovremenu odluku.
# ============================================================

def exact_integer_map(
    groups,
    factors,
    selected=K,
    max_run=MAX_RUN
):

    group_count = len(groups)

    width = (
        group_count * GROUP_SIZE
    )

    variable_count = (
        group_count * LOCAL_STATES
    )

    if factors.shape != (
        group_count,
        LOCAL_STATES
    ):

        raise ValueError(
            "Neispravna dimenzija MAP faktora."
        )

    if np.any(factors <= 0.0):

        raise ArithmeticError(
            "MAP zahteva pozitivne faktore."
        )

    objective = -np.log(
        factors.ravel()
    )

    # Mapa od ekspertnih konfiguracija do brojeva.

    membership = np.zeros(
        (
            width,
            variable_count
        ),
        dtype=np.float64
    )

    rows = []
    lower_bounds = []
    upper_bounds = []

    for group_index, group in enumerate(
        groups
    ):

        start = (
            group_index * LOCAL_STATES
        )

        end = start + LOCAL_STATES

        # Tacno jedna konfiguracija po grupi.

        row = np.zeros(
            variable_count,
            dtype=np.float64
        )

        row[start:end] = 1.0

        rows.append(row)

        lower_bounds.append(1.0)
        upper_bounds.append(1.0)

        for local_position, number in enumerate(
            group
        ):

            membership[
                number,
                start:end
            ] = LOCAL_BITS[
                :,
                local_position
            ]

    # Ukupna kardinalnost.

    rows.append(
        membership.sum(axis=0)
    )

    lower_bounds.append(
        float(selected)
    )

    upper_bounds.append(
        float(selected)
    )

    # Granica uzastopnih brojeva.
    #
    # U svakom intervalu duzine MAX_RUN + 1
    # moze biti izabrano najvise MAX_RUN elemenata.

    for start in range(
        width - max_run
    ):

        row = membership[
            start:
            start + max_run + 1
        ].sum(axis=0)

        rows.append(row)

        lower_bounds.append(
            -np.inf
        )

        upper_bounds.append(
            float(max_run)
        )

    constraint = LinearConstraint(
        np.asarray(
            rows,
            dtype=np.float64
        ),
        np.asarray(
            lower_bounds,
            dtype=np.float64
        ),
        np.asarray(
            upper_bounds,
            dtype=np.float64
        )
    )

    bounds = Bounds(
        np.zeros(variable_count),
        np.ones(variable_count)
    )

    result = milp(
        c=objective,
        integrality=np.ones(
            variable_count,
            dtype=np.int8
        ),
        bounds=bounds,
        constraints=constraint,
        options={
            "disp": False,
            "presolve": True,
            "mip_rel_gap": 0.0,
        }
    )

    if not result.success:

        raise ArithmeticError(
            f"MAP optimizacija nije uspela: {result.message}"
        )

    if result.x is None:

        raise ArithmeticError(
            "MAP optimizator nije vratio resenje."
        )

    # Provera celobrojnosti numerickog resenja.

    binary = (
        result.x > 0.5
    ).astype(np.int8)

    if np.max(
        np.abs(
            result.x - binary
        )
    ) > 1.0e-6:

        raise ArithmeticError(
            "MAP resenje nije celobrojno."
        )

    local = binary.reshape(
        group_count,
        LOCAL_STATES
    )

    if not np.all(
        local.sum(axis=1) == 1
    ):

        raise ArithmeticError(
            "Nije izabrana jedna konfiguracija po grupi."
        )

    configuration = np.argmax(
        local,
        axis=1
    )

    number_selection = (
        membership @ binary
    )

    if not np.all(
        (number_selection == 0)
        |
        (number_selection == 1)
    ):

        raise ArithmeticError(
            "Neispravna selekcija brojeva."
        )

    indices = np.flatnonzero(
        number_selection
    )

    if len(indices) != selected:

        raise ArithmeticError(
            "MAP nema trazenu kardinalnost."
        )

    numbers = tuple(
        int(index) + 1
        for index in indices
    )

    if longest_run(numbers) > max_run:

        raise ArithmeticError(
            "MAP je prekrsio ogranicenje uzastopnih brojeva."
        )

    score = float(
        np.log(
            factors[
                np.arange(group_count),
                configuration
            ]
        ).sum()
    )

    if not math.isclose(
        score,
        -float(result.fun),
        abs_tol=1.0e-7,
        rel_tol=1.0e-9
    ):

        raise ArithmeticError(
            "Rekonstrukcija MAP kriterijuma nije ispravna."
        )

    return numbers, score, configuration


# ============================================================
# 23. MARGINALNE VEROVATNOCE
#
# Racunaju se iz kompletne raspodele sedmorki.
#
# Koriste se za proveru modela.
# Ne koriste se za rangiranje NEXT kombinacije.
# ============================================================

def exact_marginals(
    groups,
    factors,
    selected=K
):

    group_count = len(groups)

    width = (
        group_count * GROUP_SIZE
    )

    polynomials = []

    for group in range(group_count):

        polynomial = np.bincount(
            LOCAL_COUNTS,
            weights=factors[group],
            minlength=GROUP_SIZE + 1
        )

        polynomials.append(
            polynomial
        )

    prefix = [
        np.asarray(
            [1.0],
            dtype=np.float64
        )
    ]

    for polynomial in polynomials:

        prefix.append(
            np.convolve(
                prefix[-1],
                polynomial
            )[:selected + 1]
        )

    suffix = [
        None
    ] * (group_count + 1)

    suffix[group_count] = np.asarray(
        [1.0],
        dtype=np.float64
    )

    for group in range(
        group_count - 1,
        -1,
        -1
    ):

        suffix[group] = np.convolve(
            polynomials[group],
            suffix[group + 1]
        )[:selected + 1]

    partition = float(
        prefix[-1][selected]
    )

    if partition <= 0.0:

        raise ArithmeticError(
            "Nulta marginalna normalizacija."
        )

    marginals = np.zeros(
        width,
        dtype=np.float64
    )

    for group_index, group in enumerate(
        groups
    ):

        outside = np.convolve(
            prefix[group_index],
            suffix[group_index + 1]
        )[:selected + 1]

        for state in range(
            LOCAL_STATES
        ):

            remaining = (
                selected
                -
                int(LOCAL_COUNTS[state])
            )

            if remaining < 0:
                continue

            if remaining >= len(outside):
                continue

            probability = (
                factors[group_index, state]
                *
                outside[remaining]
                /
                partition
            )

            marginals[group] += (
                probability
                *
                LOCAL_BITS[state]
            )

    if not np.isclose(
        marginals.sum(),
        selected,
        atol=1.0e-8,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Zbir marginalnih verovatnoca nije ispravan."
        )

    if (
        np.min(marginals) < -TOL
        or np.max(marginals) > 1.0 + TOL
    ):

        raise ArithmeticError(
            "Marginalne verovatnoce su izvan granica."
        )

    return marginals


# ============================================================
# 24. PROVERA DOZVOLJENE KOMBINACIJE
# ============================================================

def longest_run(numbers):

    numbers = tuple(
        sorted(int(value) for value in numbers)
    )

    if not numbers:
        return 0

    current = 1
    longest = 1

    for first, second in zip(
        numbers,
        numbers[1:]
    ):

        if second == first + 1:

            current += 1

        else:

            current = 1

        longest = max(
            longest,
            current
        )

    return longest


def validate_prediction(numbers):

    if len(numbers) != K:

        raise ArithmeticError(
            "NEXT nema sedam brojeva."
        )

    if len(set(numbers)) != K:

        raise ArithmeticError(
            "NEXT sadrzi ponovljene brojeve."
        )

    if min(numbers) < 1 or max(numbers) > N:

        raise ArithmeticError(
            "NEXT je izvan opsega 1-39."
        )

    if longest_run(numbers) > MAX_RUN:

        raise ArithmeticError(
            "NEXT ima vise od cetiri uzastopna broja."
        )


# ============================================================
# 25. NEZAVISNA PROVERA QISKIT EKSPERATA
#
# Analiticka provera koristi direktan prevod XOR promena
# i direktan zbir naucene amplitude svakog eksperta.
#
# U stvarnom modelu koristi se Qiskit izlaz.
# ============================================================

def verify_quantum_experts():

    tables = np.empty(
        (
            EXPERTS,
            LOCAL_STATES,
            LOCAL_STATES
        ),
        dtype=np.float64
    )

    positions = np.arange(
        LOCAL_STATES,
        dtype=np.float64
    )

    for expert in range(EXPERTS):

        for context in range(
            LOCAL_STATES
        ):

            values = (
                1.0
                +
                0.42
                *
                np.sin(
                    (expert + 1)
                    *
                    (positions + 0.21)
                    +
                    context * 0.37
                )
            )

            tables[
                expert,
                context
            ] = values / values.sum()

    test_routings = (
        (1.0, 1.0, 1.0, 1.0),
        (1.0, 2.0, 3.0, 4.0),
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )

    destinations = np.arange(
        LOCAL_STATES,
        dtype=np.int64
    )

    for routing in test_routings:

        circuit = build_quantum_expert_circuit(
            routing
        )

        measured = quantum_expert_distribution(
            tables,
            circuit
        )

        weights = np.asarray(
            routing,
            dtype=np.float64
        )

        for earlier in range(
            LOCAL_STATES
        ):

            for latest in range(
                LOCAL_STATES
            ):

                change = (
                    latest ^ earlier
                )

                expected_amplitude = (
                    weights[0]
                    *
                    np.sqrt(
                        tables[
                            0,
                            0,
                            destinations
                        ]
                    )
                    +
                    weights[1]
                    *
                    np.sqrt(
                        tables[
                            1,
                            latest,
                            destinations ^ latest
                        ]
                    )
                    +
                    weights[2]
                    *
                    np.sqrt(
                        tables[
                            2,
                            earlier,
                            destinations ^ earlier
                        ]
                    )
                    +
                    weights[3]
                    *
                    np.sqrt(
                        tables[
                            3,
                            change,
                            destinations ^ change
                        ]
                    )
                )

                expected = (
                    expected_amplitude ** 2
                )

                expected /= expected.sum()

                if not np.allclose(
                    measured[
                        earlier,
                        latest
                    ],
                    expected,
                    atol=TOL,
                    rtol=0.0
                ):

                    raise ArithmeticError(
                        "Qiskit ekspertno kombinovanje nije ispravno."
                    )


# ============================================================
# 26. EGZAKTNA PROVERA NORMALIZACIJE I MAP-a
#
# Smanjeni deterministicki prostor od 12 brojeva.
#
# Porede se:
#
# - polinomska particiona funkcija
# - iscrpna pretraga svih sedmorki
# - marginalne raspodele
# - celobrojni MAP maksimum
# ============================================================

def verify_distribution_and_map():

    groups = np.asarray(
        [
            [0, 4, 8],
            [1, 5, 9],
            [2, 6, 10],
            [3, 7, 11],
        ],
        dtype=np.int64
    )

    width = 12

    positions = np.arange(
        LOCAL_STATES,
        dtype=np.float64
    )

    factors = np.empty(
        (
            len(groups),
            LOCAL_STATES
        ),
        dtype=np.float64
    )

    for group in range(len(groups)):

        factors[group] = (
            0.65
            +
            0.24
            *
            np.cos(
                (group + 1)
                *
                (positions + 0.35)
            )
        )

    partition = float(
        cardinality_partition(
            factors[None, :, :],
            selected=K
        )[0]
    )

    exhaustive = {}

    total = 0.0

    reference_marginals = np.zeros(
        width,
        dtype=np.float64
    )

    for indices in combinations(
        range(width),
        K
    ):

        binary = np.zeros(
            width,
            dtype=np.int8
        )

        binary[list(indices)] = 1

        configuration = (
            binary[groups] @ BIT_POWERS
        )

        mass = float(
            np.prod(
                factors[
                    np.arange(len(groups)),
                    configuration
                ]
            )
        )

        numbers = tuple(
            index + 1
            for index in indices
        )

        exhaustive[numbers] = mass

        total += mass

        reference_marginals += (
            binary * mass
        )

    if not math.isclose(
        partition,
        total,
        abs_tol=TOL,
        rel_tol=1.0e-10
    ):

        raise ArithmeticError(
            "Particiona funkcija nije ispravna."
        )

    reference_marginals /= total

    calculated_marginals = exact_marginals(
        groups,
        factors,
        selected=K
    )

    if not np.allclose(
        reference_marginals,
        calculated_marginals,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Marginalne raspodele nisu ispravne."
        )

    for max_run in (
        2,
        3,
        4,
        7
    ):

        allowed = {
            numbers: mass
            for numbers, mass in exhaustive.items()
            if longest_run(numbers) <= max_run
        }

        if not allowed:
            continue

        expected = max(
            allowed.values()
        )

        numbers, score, _ = exact_integer_map(
            groups,
            factors,
            selected=K,
            max_run=max_run
        )

        if numbers not in allowed:

            raise ArithmeticError(
                "Celobrojni MAP je vratio nedozvoljenu kombinaciju."
            )

        if not math.isclose(
            math.exp(score),
            expected,
            abs_tol=1.0e-8,
            rel_tol=1.0e-8
        ):

            raise ArithmeticError(
                "Celobrojni MAP maksimum nije ispravan."
            )

        if not math.isclose(
            allowed[numbers],
            expected,
            abs_tol=1.0e-8,
            rel_tol=1.0e-8
        ):

            raise ArithmeticError(
                "Rekonstrukcija MAP kombinacije nije ispravna."
            )


# ============================================================
# 27. PROVERA KOMBINATORNE NEUTRALNOSTI
#
# Referentna kontrolna raspodela koristi se samo
# za internu matematicku proveru.
#
# Grupisanje ne sme proizvesti vestacku prednost
# konfiguracijama odredjene kardinalnosti.
# ============================================================

def verify_combinatorial_neutrality():

    weights = np.exp(
        REFERENCE_LOG
        -
        REFERENCE_LOG.max()
    )

    weights /= weights.sum()

    probabilities = np.broadcast_to(
        weights,
        (
            1,
            GROUP_COUNT,
            LOCAL_STATES
        )
    ).copy()

    logits = quantum_logits(
        probabilities
    )

    if not np.allclose(
        logits,
        0.0,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Vestacka pristrasnost lokalnih grupa."
        )

    factors = temperature_factors(
        logits,
        1.0
    )

    partition = float(
        cardinality_partition(
            factors
        )[0]
    )

    expected = math.comb(
        N,
        K
    )

    if not math.isclose(
        partition,
        expected,
        abs_tol=1.0e-6,
        rel_tol=1.0e-10
    ):

        raise ArithmeticError(
            "Kombinatorna neutralnost nije ispravna."
        )


# ============================================================
# 28. ZAVRSNO UCENJE NA CELOJ ISTORIJI
#
# Ponovo se uce:
#
# - struktura lokalnih grupa
# - sva cetiri eksperta
# - sve raspolozive istorijske konfiguracije
# - Qiskit ekspertne amplitude
#
# Zadrzavaju se prethodno izabrane relativne
# amplitude eksperata i naucena temperatura.
# ============================================================

def final_next(
    states,
    parameters
):

    groups = learn_groups(
        states
    )

    experts = learn_experts(
        states,
        groups,
        parameters.pooling
    )

    joint = compile_quantum_experts(
        experts,
        parameters.routing
    )

    encoded = encode_groups(
        states,
        groups
    )

    latest = encoded[-1:]

    earlier = encoded[-2:-1]

    probabilities = select_quantum_outputs(
        joint,
        latest,
        earlier
    )

    logits = quantum_logits(
        probabilities
    )

    factors = temperature_factors(
        logits,
        parameters.temperature
    )[0]

    (
        prediction,
        raw_score,
        configuration
    ) = exact_integer_map(
        groups,
        factors,
        selected=K,
        max_run=MAX_RUN
    )

    validate_prediction(
        prediction
    )

    partition = float(
        cardinality_partition(
            factors[None, :, :]
        )[0]
    )

    log_probability = (
        raw_score
        -
        math.log(partition)
    )

    if not math.isfinite(log_probability):

        raise ArithmeticError(
            "Neispravna NEXT log-verovatnoca."
        )

    if log_probability > TOL:

        raise ArithmeticError(
            "NEXT verovatnoca prelazi 1."
        )

    # Nezavisna rekonstrukcija ekspertnih konfiguracija.

    binary = np.zeros(
        (1, N),
        dtype=np.int8
    )

    binary[
        0,
        np.asarray(
            prediction,
            dtype=np.int64
        ) - 1
    ] = 1

    reconstructed = encode_groups(
        binary,
        groups
    )[0]

    if not np.array_equal(
        configuration,
        reconstructed
    ):

        raise ArithmeticError(
            "Neispravna rekonstrukcija ekspertnih odluka."
        )

    observed = float(
        observed_log_probabilities(
            logits,
            reconstructed[None, :],
            parameters.temperature
        )[0]
    )

    if not math.isclose(
        observed,
        log_probability,
        abs_tol=TOL,
        rel_tol=0.0
    ):

        raise ArithmeticError(
            "NEXT verovatnoca nije ispravno rekonstruisana."
        )

    marginals = exact_marginals(
        groups,
        factors
    )

    if DETAILS:

        print()
        print("Zavrsna Quantum Laya dijagnostika")

        print(
            f"Istorijskih kola: {len(states)}"
        )

        print(
            f"Jednokoracnih prelaza: {len(states) - 1}"
        )

        print(
            f"Dvokoracnih konteksta: {len(states) - 2}"
        )

        print(
            f"Pooling: {parameters.pooling:.4f}"
        )

        print(
            f"Temperatura: {parameters.temperature:.8f}"
        )

        print(
            f"Ekspertne amplitude: {parameters.routing}"
        )

        for index, group in enumerate(
            groups,
            start=1
        ):

            numbers = tuple(
                int(value) + 1
                for value in group
            )

            print(
                f"Grupa {index:02d} | {numbers}"
            )

        print(
            f"NEXT log P: {log_probability:.10f}"
        )

        print(
            f"NEXT P: {math.exp(log_probability):.12e}"
        )

        print(
            f"Najduzi uzastopni niz: "
            f"{longest_run(prediction)}"
        )

    return (
        prediction,
        log_probability,
        marginals,
        groups
    )


# ============================================================
# 29. OBRADA JEDNOG CSV-a
# ============================================================

def process_file(path):

    draws = load_csv(
        path
    )

    states = encode_draws(
        draws
    )

    (
        train_end,
        routing_end,
        calibration_end
    ) = chronological_split(
        len(states)
    )

    (
        pooling,
        routing,
        validation_nll,
        groups,
        encoded,
        joint_tables
    ) = select_expert_configuration(
        states,
        train_end,
        routing_end
    )

    calibration_logits, calibration_actual = (
        interval_logits(
            joint_tables,
            encoded,
            routing_end,
            calibration_end
        )
    )

    temperature, calibration_nll = (
        fit_temperature(
            calibration_logits,
            calibration_actual
        )
    )

    parameters = Parameters(
        pooling=pooling,
        routing=routing,
        temperature=temperature
    )

    (
        test_nll,
        uncalibrated_test_nll
    ) = evaluate_test(
        joint_tables,
        encoded,
        calibration_end,
        temperature
    )

    (
        prediction,
        log_probability,
        marginals,
        final_groups
    ) = final_next(
        states,
        parameters
    )

    if DETAILS:

        print()
        print(f"CSV: {path.name}")

        print(
            f"Trening: {train_end}"
        )

        print(
            f"Validacija: {routing_end - train_end}"
        )

        print(
            f"Kalibracija: {calibration_end - routing_end}"
        )

        print(
            f"Test: {len(states) - calibration_end}"
        )

        print(
            f"Kalibracioni NLL: {calibration_nll:.8f}"
        )

    return Result(
        filename=path.name,
        parameters=parameters,
        validation_nll=validation_nll,
        calibration_nll=calibration_nll,
        test_nll=test_nll,
        uncalibrated_test_nll=uncalibrated_test_nll,
        prediction=prediction,
        log_probability=log_probability,
        marginals=marginals,
        groups=final_groups
    )


# ============================================================
# 30. PROVERA ISTIH NEXT KOMBINACIJA
# ============================================================

def check_duplicate_predictions(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.prediction != second.prediction:
            continue

        same_groups = np.array_equal(
            first.groups,
            second.groups
        )

        difference = float(
            np.max(
                np.abs(
                    first.marginals
                    -
                    second.marginals
                )
            )
        )

        print()
        print("PROVERA ISTOG NEXT REZULTATA")
        print(first.filename)
        print(second.filename)

        if (
            same_groups
            and difference <= TOL
        ):

            print(
                "Upozorenje: gotovo identicni ekspertni modeli."
            )

        else:

            print(
                "Razliciti ekspertni modeli imaju isti MAP maksimum."
            )

        if DETAILS:

            print(
                f"Iste grupe: {same_groups}"
            )

            print(
                f"Razlika marginalnih raspodela: "
                f"{difference:.12e}"
            )


# ============================================================
# 31. KRATAK ISPIS
# ============================================================

def print_result(result):

    formatted = " ".join(
        f"{number:02d}"
        for number in result.prediction
    )

    calibration_gain = (
        result.uncalibrated_test_nll
        -
        result.test_nll
    )

    print()
    print(result.filename)

    print(
        f"VALIDACIJA | NLL "
        f"{result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL "
        f"{result.test_nll:.8f}"
    )

    print(
        f"KALIBRACIJA | T "
        f"{result.parameters.temperature:.5f} | "
        f"Dobitak {calibration_gain:+.8f}"
    )

    print(
        f"NEXT       | {formatted}"
    )


# ============================================================
# 32. MAIN
# ============================================================

def main():

    print("=" * 68)
    print("Quantum Laya V1")
    print("Non-Autoregressive | Four Specialized Quantum Experts")
    print("Qiskit Coherent Routing | Temperature Calibration | MILP")
    print("=" * 68)

    verify_quantum_experts()

    verify_distribution_and_map()

    verify_combinatorial_neutrality()

    if DETAILS:

        print("Quantum ekspertna evolucija: OK")
        print("Normalizacija raspodele: OK")
        print("Marginalne verovatnoce: OK")
        print("Celobrojni MAP maksimum: OK")
        print("Kombinatorna neutralnost: OK")

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

        print_result(
            result
        )

    check_duplicate_predictions(
        results
    )

    print()
    print("=" * 68)


if __name__ == "__main__":

    main()



"""
====================================================================
Quantum Laya V1
Non-Autoregressive | Four Specialized Quantum Experts
Qiskit Coherent Routing | Temperature Calibration | MILP
====================================================================

loto7_4736_k99.csv
VALIDACIJA | NLL 16.58126148
TEST       | NLL 16.54967026
KALIBRACIJA | T 3.85712 | Dobitak +0.01743328
NEXT       | 03 10 17 23 25 31 34

loto7_4736_k99_loto_2990.csv
VALIDACIJA | NLL 16.55421488
TEST       | NLL 16.54767486
KALIBRACIJA | T 5.00000 | Dobitak +0.02674746
NEXT       | 08 09 22 28 33 34 38

loto7_4736_k99_loto_plus_1746.csv
VALIDACIJA | NLL 16.61235762
TEST       | NLL 16.55319285
KALIBRACIJA | T 5.00000 | Dobitak +0.05968295
NEXT       | 05 06 08 21 23 32 39

====================================================================
"""



"""
- Neautoregresivna predikcija — istovremeno formiranje zajedničke raspodele cele sedmorke.
- Specijalizovane ekspertne glave — različiti eksperti uče različite istorijske zavisnosti.
- Temperaturna kalibracija — podešavanje koncentracije prediktivne raspodele na hronološki izdvojenim podacima.

Qiskit će formira ekspertne amplitude i njihovu zajedničku superpoziciju. 
Kalibracija koristi NLL kompletnih sedmorki.


V1 koristi tri osnovne ideje Laye — neautoregresivno odlučivanje, specijalizovane eksperte i temperaturnu kalibraciju.

Ekspert	    Šta uči
E0	        Zajedničku strukturu istorijskih kombinacija
E1	        Promene u odnosu na poslednje kolo
E2	        Promene u odnosu na pretposlednje kolo
E3	        Promene između dva prethodna kola i narednog ishoda


Qiskit koristi 11 qubita za istovremeno predstavljanje eksperata, njihovih ishoda i istorijskih konteksta. 
Kontrolisane kvantne operacije povezuju njihove amplitude.

Završni izbor koristi celobrojnu optimizaciju nad zajedničkom raspodelom. 
Ne zahteva instaliranje Laye, PyTorch-a niti preuzimanje jezičkog modela. 
Koristim sopstvenu numeričku adaptaciju njene arhitekture.



Quantum deo — Qiskit izvršava Toffoli operacije, kontrolisane rotacije i koherentno sabiranje amplituda četiri eksperta. Dobijene raspodele direktno ulaze u predikciju.

Klasični deo — učenje grupa i ekspertnih tabela, izbor relativnih amplituda, temperaturna kalibracija i MILP optimizacija.

Pozitivan Dobitak u ispisu označava poboljšanje testnog NLL-a nakon kalibracije. Temperatura menja koncentraciju raspodele, dok izbor eksperata može promeniti samu NEXT kombinaciju.

Matematički sam pregledao konstrukciju kvantnog kola, normalizaciju i dekoder. 
Ugrađene su dodatne provere na smanjenom prostoru. 
"""
