"""Associate temporally supported ball contacts into shot-scoped transfers."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
import math

from pitchlens.ball_contact import (
    Box, Contact, Point, TeamId, TrackKey, nearest_contact, observed_ball, pitch_point, track_box,
)
from pitchlens.video_timing import FrameClock, is_finite_number


@dataclass(frozen=True)
class PassConfig:
    max_normalized_contact_distance: float = 0.5
    min_contact_margin: float = 0.1
    min_contact_seconds: float = 0.05
    min_normalized_travel: float = 0.75
    min_transfer_seconds: float = 0.08
    max_transfer_seconds: float = 3.0
    max_observation_gap_seconds: float = 0.2
    min_travel_samples: int = 2
    contact_based: bool = True
    acquisition_distance: float = 0.38
    max_relative_contact_speed: float = 2.4
    contact_jitter: float = 0.07
    source_recent_contact_seconds: float = 0.10
    max_pitch_contact_distance_m: float = 0.9
    min_flight_directness: float = 0.50
    max_gap_speed: float = 35.
    one_touch_distance: float = 0.22
    one_touch_min_speed: float = 3.
    one_touch_min_turn_degrees: float = 55.
    one_touch_max_turn_degrees: float = 135.

    def __post_init__(self):
        for name in ('max_normalized_contact_distance', 'min_contact_seconds', 'min_normalized_travel',
                     'min_transfer_seconds', 'max_transfer_seconds', 'max_observation_gap_seconds',
                     'acquisition_distance', 'max_relative_contact_speed', 'contact_jitter',
                     'source_recent_contact_seconds', 'max_pitch_contact_distance_m', 'min_flight_directness',
                     'max_gap_speed', 'one_touch_distance', 'one_touch_min_speed',
                     'one_touch_min_turn_degrees', 'one_touch_max_turn_degrees'):
            value = getattr(self, name)
            if not is_finite_number(value) or value <= 0:
                raise ValueError(f'{name} must be positive and finite')
        if not is_finite_number(self.min_contact_margin) or not 0 <= self.min_contact_margin <= self.max_normalized_contact_distance:
            raise ValueError('min_contact_margin must be between zero and the contact distance limit')
        if (self.min_transfer_seconds > self.max_transfer_seconds
                or self.max_observation_gap_seconds > self.max_transfer_seconds):
            raise ValueError('Transfer duration bounds must accommodate the minimum duration and observation gap')
        if type(self.min_travel_samples) is not int or self.min_travel_samples < 2:
            raise ValueError('min_travel_samples must be an integer of at least 2')
        if (type(self.contact_based) is not bool
                or not self.one_touch_distance <= self.acquisition_distance
                or not self.one_touch_min_turn_degrees < self.one_touch_max_turn_degrees <= 180
                or self.min_flight_directness > 1):
            raise ValueError('Invalid contact and flight thresholds')


@dataclass(frozen=True)
class _BallSample:
    frame: int
    seconds: float
    xy: Point
    pitch: Point | None = None


def _relative(ball: Point, box: Box) -> Point:
    x1, y1, x2, y2 = box
    height = y2 - y1
    return (ball[0] - (x1 + x2) / 2) / height, (ball[1] - y2) / height


@dataclass(frozen=True)
class _Player:
    box: Box
    team: TeamId | None
    pitch: Point | None

    def offset(self, sample: _BallSample, space: str, pitch_scale: float) -> Point | None:
        if space == 'image':
            return _relative(sample.xy, self.box)
        if self.pitch is not None and sample.pitch is not None:
            return tuple((ball - foot) * pitch_scale for ball, foot in zip(sample.pitch, self.pitch))
        return None


@dataclass
class _ContactRun:
    first: _BallSample
    last: _BallSample
    contact: Contact
    box: Box
    first_contact: Contact
    teams: set[TeamId] = field(default_factory=set)
    possession_confirmed: bool = False
    missing_ball: bool = False
    relative_supported: bool = False
    signal: str | None = None
    approach: Point | None = None
    approach_seconds: float | None = None
    turn_degrees: float | None = None

    @property
    def contact_supported(self) -> bool:
        return self.possession_confirmed or self.relative_supported or self.signal == 'one_touch'

    def update(self, sample: _BallSample, contact: Contact, box: Box, confirmed: bool):
        self.last, self.contact, self.box = sample, contact, box
        if contact.team is not None:
            self.teams.add(contact.team)
        self.possession_confirmed |= confirmed
        self.missing_ball = False

    def team_at_endpoint(self, *, at_reception: bool = False) -> TeamId | None:
        if len(self.teams) != 1 or self.contact.team is None:
            return None
        return self.first_contact.team if at_reception else self.contact.team


@dataclass
class _Flight:
    source: _ContactRun
    travel: list[tuple[_BallSample, Point]]
    last_supported: _BallSample
    max_gap: float
    clear_travel: bool
    missing_ball: bool = False
    missing_source: bool = False
    bridged_ball_gap: bool = False
    bridged_source_gap: bool = False
    source_left_after_reception: bool = False
    receiver: _ContactRun | None = None
    relative_travel: float = 0.
    image_travel: float = 0.
    observed_relative_motion: float = 0.
    observed_image_motion: float = 0.
    pitch_scale: float = 0.
    pitch_motion: float = 0.
    pitch_net: float = 0.
    pitch_continuous: bool = True
    pending_gap: list[tuple[int, float]] = field(default_factory=list)
    recovered: list[dict] = field(default_factory=list)

    def measure_travel(self, sample: _BallSample, relative: Point):
        height = self.source.box[3] - self.source.box[1]
        self.relative_travel = math.dist(_relative(self.source.last.xy, self.source.box), relative)
        self.image_travel = math.dist(self.source.last.xy, sample.xy) / height
        self.pitch_continuous &= sample.pitch is not None and self.source.last.pitch is not None
        if self.pitch_continuous:
            self.pitch_net = math.dist(self.source.last.pitch, sample.pitch) * self.pitch_scale

    def add_travel_sample(self, sample: _BallSample, relative: Point):
        previous, previous_relative = self.travel[-1]
        self.pitch_continuous &= sample.pitch is not None and previous.pitch is not None
        if sample.frame == previous.frame + 1:
            height = self.source.box[3] - self.source.box[1]
            self.observed_relative_motion += math.dist(relative, previous_relative)
            self.observed_image_motion += math.dist(sample.xy, previous.xy) / height
            if self.pitch_continuous:
                self.pitch_motion += math.dist(sample.pitch, previous.pitch) * self.pitch_scale
        self.travel.append((sample, relative))

    def travel_rejection(self, config: PassConfig, sample: _BallSample) -> str | None:
        if sample.seconds - self.travel[0][0].seconds < config.min_transfer_seconds - 1e-9:
            return 'short_transfer'
        if len(self.travel) < config.min_travel_samples:
            return 'insufficient_travel_samples'
        if not self.clear_travel:
            return 'no_clear_travel'
        calibrated = config.contact_based and self.pitch_scale and self.pitch_continuous
        net = self.pitch_net if calibrated else min(self.relative_travel, self.image_travel)
        motion = self.pitch_motion if calibrated else min(self.observed_relative_motion, self.observed_image_motion)
        if net < config.min_normalized_travel or motion < config.min_normalized_travel / 4:
            return 'insufficient_travel'
        path = self.pitch_motion if calibrated else self.observed_relative_motion
        if config.contact_based and net < config.min_flight_directness * path:
            return 'incoherent_travel'
        return None


def _event_counts() -> dict[str, int]:
    return dict.fromkeys(('detected_passes', 'received_passes', 'possible_turnovers_from',
                          'possible_turnovers_to', 'unclassified_transfers_from',
                          'unclassified_transfers_to', 'completed_passes', 'interceptions'), 0)


class PassDetector:
    """Track source contact, separated flight and reception within a single shot."""

    def __init__(self, fps: float, team_ids: tuple[TeamId, TeamId], config: PassConfig | None = None):
        if not is_finite_number(fps) or fps <= 0:
            raise ValueError('fps must be positive and finite')
        if len(team_ids) != 2 or team_ids[0] == team_ids[1] or any(type(team) not in (str, int) for team in team_ids):
            raise ValueError('Expected two distinct team identities')
        self.config = config or PassConfig()
        self._clock = FrameClock(fps)
        self._time = 0.
        self._segment: int | None = None
        self._contact: _ContactRun | None = None
        self._flight: _Flight | None = None
        self._teams = {team: _event_counts() for team in team_ids}
        self._players: dict[TrackKey, dict[str, int]] = {}
        self._events: list[dict] = []
        self._counts: Counter[str] = Counter()
        self._rejections: Counter[str] = Counter()
        self._latest_rejection: str | None = None
        self._frames = self._observed_frames = self._usable_frames = 0
        self._analyzed_seconds = 0.
        self._previous_sample: _BallSample | None = None
        self._previous_players: dict[TrackKey, _Player] = {}

    @property
    def _pitch_scale(self) -> float:
        return self.config.max_normalized_contact_distance / self.config.max_pitch_contact_distance_m

    def _reject(self, reason: str):
        if self._flight is not None:
            self._rejections[reason] += 1
            self._latest_rejection = reason
        self._flight = None
        self._contact = None

    def _run(self, run: _ContactRun | None, sample: _BallSample, contact: Contact, box: Box,
             confirmed: bool) -> _ContactRun:
        config = self.config
        if run is not None and config.contact_based:
            duration = sample.seconds - run.first.seconds
            drift = math.dist(contact.relative_offset, run.first_contact.relative_offset)
            step = math.dist(contact.relative_offset, run.contact.relative_offset)
            close = contact.distance <= config.acquisition_distance
            previously_close = run.contact.distance <= config.acquisition_distance
            if (sample.frame != run.last.frame + 1 or contact.coordinate_space != run.contact.coordinate_space
                    or close != previously_close
                    or drift > config.contact_jitter + config.max_relative_contact_speed * duration
                    or step > config.contact_jitter + config.max_relative_contact_speed * (sample.seconds - run.last.seconds)):
                # Retain the legacy possession-backed contact run across geometry jitter.
                if not (confirmed and run.possession_confirmed and contact.key == run.contact.key):
                    run = None
        if run is None or run.contact.key != contact.key:
            run = _ContactRun(sample, sample, contact, box, contact)
            previous_player = self._previous_players.get(contact.key)
            previous = self._previous_sample
            if self.config.contact_based and previous_player and previous and previous.frame == sample.frame - 1:
                run.approach = previous_player.offset(previous, contact.coordinate_space, self._pitch_scale)
                run.approach_seconds = sample.seconds - previous.seconds
        run.update(sample, contact, box, confirmed)
        if confirmed:
            run.signal = 'possession'
        elif (config.contact_based and contact.coordinate_space == run.first_contact.coordinate_space
              and sample.seconds - run.first.seconds >= config.min_contact_seconds - 1e-9
              and max(run.first_contact.distance, contact.distance) <= config.acquisition_distance):
            run.relative_supported = True
            run.signal = run.signal or 'relative_control'
        return run

    def update(self, frame_index: int, segment: int, camera_cut: bool, tracks: Sequence[dict], *,
               timestamp_seconds: float | None = None, ambiguous_ball: bool = False,
               possession: dict | None = None, pitch_ball: dict | None = None) -> dict:
        self._latest_rejection = None
        if self._clock.frame_index is not None and frame_index <= self._clock.frame_index:
            self._reject('invalid_timing')
            self._previous_sample = None
            self._previous_players = {}
            return self._frame_output(None)
        elapsed, _, valid_clock = self._clock.step(frame_index, timestamp_seconds)
        self._frames += 1
        if any(t['class_id'] == 3 and t.get('observed') is True for t in tracks):
            self._observed_frames += 1
        if elapsed is None:
            self._time = (timestamp_seconds if valid_clock and self._clock.has_positive_timestamp
                          and timestamp_seconds is not None else frame_index / self._clock.fps)
        else:
            self._time += elapsed
            self._analyzed_seconds += elapsed
        if camera_cut or segment != self._segment:
            self._reject('camera_cut')
        elif elapsed is None:
            self._reject('invalid_timing' if not valid_clock else 'frame_or_timing_gap')
        elif elapsed > self.config.max_observation_gap_seconds + 1e-9:
            self._reject('observation_gap')
        if camera_cut or segment != self._segment or elapsed is None or elapsed > self.config.max_observation_gap_seconds + 1e-9:
            self._previous_sample = None
            self._previous_players = {}
        self._segment = segment
        ball, _, reason = observed_ball(tracks, ambiguous_ball)
        self._usable_frames += ball is not None
        if not valid_clock:
            return self._frame_output(None)

        candidate = None
        projected = pitch_point(pitch_ball) if self.config.contact_based else None
        if ball is not None:
            candidate, reason = nearest_contact(
                segment, tracks, ball, self._teams, self.config.max_normalized_contact_distance,
                self.config.min_contact_margin, pitch_ball=projected, pitch_scale=self._pitch_scale,
            )
        owner = possession.get('owner') if possession is not None and possession.get('state') == 'confirmed' else None
        owner_key = tuple(owner.get(field) for field in ('segment', 'class_id', 'track_id')) if owner else None
        sample = _BallSample(frame_index, self._time, ball, projected) if ball is not None else None
        if self._flight is not None and reason in ('missing_ball', 'unobserved_ball') and self.config.contact_based:
            self._flight.pending_gap.append((frame_index, self._time))
        event = self._advance(segment, tracks, sample, candidate, reason, owner_key)
        return self._frame_output(event)

    def _advance(self, segment: int, tracks: Sequence[dict], sample: _BallSample | None,
                 contact: Contact | None, reason: str | None, owner: TrackKey | None) -> dict | None:
        players = {}
        for item in tracks:
            track_id, class_id = item['track_id'], item['class_id']
            if item.get('observed') is True and type(track_id) is int and class_id in (0, 1):
                box = track_box(item)
                if box is not None:
                    team = item.get('team')
                    team = team if type(team) in (int, str) and team in self._teams else None
                    projected = pitch_point(item.get('pitch')) if sample is not None and sample.pitch is not None else None
                    players[segment, class_id, track_id] = _Player(box, team, projected)
        event = self._advance_state(players, sample, contact, reason, owner)
        self._previous_sample = sample
        self._previous_players = players if sample is not None else {}
        return event

    def _advance_state(self, players: dict[TrackKey, _Player], sample: _BallSample | None,
                       contact: Contact | None, reason: str | None, owner: TrackKey | None) -> dict | None:
        config = self.config
        confirmed = contact is not None and contact.key == owner
        if self._flight is not None:
            event = self._continue_flight(players, sample, contact, reason, owner)
            if self._flight is not None or event is not None:
                return event

        source = self._contact
        same = source is not None and contact is not None and contact.key == source.contact.key
        if confirmed or (config.contact_based and contact is not None and owner is None
                         and (source is None or same or not source.contact_supported)):
            if confirmed or contact.distance <= config.acquisition_distance:
                run = self._run(source, sample, contact, players[contact.key].box, confirmed)
                if not (same and source.contact_supported and not run.contact_supported):
                    self._contact = run
                return None
        if source is None:
            return None
        position = players.get(source.contact.key)
        gap = self._time - source.last.seconds
        if (not source.contact_supported or position is None or gap > config.max_observation_gap_seconds + 1e-9
                or reason in ('ambiguous_ball', 'invalid_ball') or (owner is not None and owner != source.contact.key)):
            self._contact = None
        elif sample is not None and owner is None:
            self._launch(source, position, sample, contact, reason)
        elif sample is None:
            source.missing_ball = True
        return None

    def _launch(self, source: _ContactRun, position: _Player, sample: _BallSample,
                contact: Contact | None, reason: str | None):
        config = self.config
        if position.team is not None:
            source.teams.add(position.team)
        relative = _relative(sample.xy, position.box)
        offset = position.offset(sample, 'pitch', self._pitch_scale) or relative
        if math.hypot(*offset) > config.max_normalized_contact_distance and reason != 'ambiguous_owner':
            self._flight = _Flight(source, [(sample, relative)], sample, sample.seconds - source.last.seconds,
                                   contact is None, bridged_ball_gap=source.missing_ball,
                                   pitch_scale=self._pitch_scale if sample.pitch is not None else 0.,
                                   pitch_continuous=sample.pitch is not None and source.last.pitch is not None)
            self._contact = None

    def _continue_flight(self, players: dict[TrackKey, _Player], sample: _BallSample | None,
                         contact: Contact | None, reason: str | None, owner: TrackKey | None) -> dict | None:
        flight = self._flight
        config = self.config
        source_key = flight.source.contact.key
        source = players.get(source_key)
        if reason in ('ambiguous_ball', 'invalid_ball', 'ambiguous_owner'):
            self._reject(reason)
        elif owner == source_key or (not config.contact_based and contact is not None and contact.key == source_key):
            self._reject('source_recontact')
        elif self._time - flight.last_supported.seconds > config.max_observation_gap_seconds + 1e-9:
            self._reject('source_track_lost' if flight.missing_source else 'observation_gap')
        elif not config.contact_based and owner is not None and (contact is None or owner != contact.key):
            self._reject('conflicting_owner')
        elif self._time - flight.travel[0][0].seconds > config.max_transfer_seconds + 1e-9:
            if source is not None and sample is not None and not (flight.missing_ball or flight.missing_source):
                relative = _relative(sample.xy, source.box)
                flight.measure_travel(sample, relative)
                offset = source.offset(sample, 'pitch', self._pitch_scale) or relative
                if (math.hypot(*offset) > config.max_normalized_contact_distance
                        and flight.travel_rejection(config, sample) is None):
                    return self._complete(flight, 'receiver_unconfirmed', sample)
            self._reject('transfer_timeout')
        else:
            return self._observe_flight(flight, source, sample, contact, owner, players)
        return None

    def _observe_flight(self, flight: _Flight, source: _Player | None,
                        sample: _BallSample | None, contact: Contact | None, owner: TrackKey | None,
                        players: dict[TrackKey, _Player]) -> dict | None:
        receiver = flight.receiver
        if receiver is not None and contact is not None and contact.key != receiver.contact.key:
            self._reject('receiver_identity_changed')
            return None
        if source is None:
            # Freeze travel geometry once a distinct receiver has been observed.
            # Otherwise, only the original ID can resume the flight after a gap.
            if receiver is None:
                if contact is not None or owner is not None:
                    self._reject('source_track_lost')
                else:
                    flight.missing_source = True
                return None
            if contact is None:
                self._reject('source_track_lost')
                return None
            flight.source_left_after_reception = True
        if sample is None:
            flight.missing_ball = True
            flight.receiver = None
            return None
        if (flight.missing_ball or flight.missing_source) and contact is not None:
            self._reject('source_track_lost' if flight.missing_source else 'observation_gap_at_reception')
            return None
        gap = sample.seconds - flight.last_supported.seconds
        if flight.pending_gap and not self._bridge(flight, sample, gap):
            self._reject('discontinuous_ball_gap')
            return None
        flight.max_gap = max(flight.max_gap, gap)
        flight.last_supported = sample
        flight.bridged_ball_gap |= flight.missing_ball
        flight.bridged_source_gap |= flight.missing_source
        flight.missing_ball = flight.missing_source = False

        if source is not None:
            if source.team is not None:
                flight.source.teams.add(source.team)
            relative = _relative(sample.xy, source.box)
            offset = source.offset(sample, 'pitch', self._pitch_scale) or relative
            distance = math.hypot(*offset)
            if distance <= self.config.max_normalized_contact_distance:
                if (self.config.contact_based and distance > self.config.acquisition_distance and receiver is None
                        and sample.seconds - flight.travel[0][0].seconds <= self.config.source_recent_contact_seconds):
                    return None
                self._reject('source_recontact')
                return None
            flight.measure_travel(sample, relative)

        if contact is None and receiver is not None and self.config.contact_based:
            turn = self._observed_turn(receiver, players.get(receiver.contact.key), sample)
            if turn is not None and turn >= self.config.one_touch_min_turn_degrees:
                receiver_team = receiver.team_at_endpoint(at_reception=True)
                if (turn <= self.config.one_touch_max_turn_degrees and receiver_team is not None
                        and receiver_team == flight.source.team_at_endpoint()):
                    receiver.signal = 'one_touch'
                    receiver.turn_degrees = turn
                    event = self._complete(flight, confirmation=sample)
                    self._launch(receiver, players[receiver.contact.key], sample, None, 'no_nearby_player')
                    return event
                self._reject('possible_deflection')
                return None

        failure = flight.travel_rejection(self.config, sample) if receiver is None else None
        if contact is None or (failure and owner is None):
            flight.receiver = None
            flight.clear_travel |= contact is None
            flight.add_travel_sample(sample, relative)
            return None

        if failure:
            self._reject(failure)
            return None

        flight.receiver = receiver = self._run(receiver, sample, contact, players[contact.key].box, owner == contact.key)
        if ((owner == contact.key or receiver.relative_supported)
                and sample.seconds - receiver.first.seconds >= self.config.min_contact_seconds - 1e-9):
            if owner != contact.key:
                receiver.signal = 'relative_control'
            return self._complete(flight)
        return None

    def _bridge(self, flight: _Flight, sample: _BallSample, elapsed: float) -> bool:
        """Interpolate bracketed, plausible travel without supplying contact or motion credit."""
        previous = flight.last_supported
        height = flight.source.box[3] - flight.source.box[1]
        if previous.pitch is not None and sample.pitch is not None:
            speed = self._pitch_scale * math.dist(previous.pitch, sample.pitch) / elapsed
        else:
            speed = math.dist(previous.xy, sample.xy) / (height * elapsed)
        if speed > self.config.max_gap_speed:
            return False
        for frame, seconds in flight.pending_gap:
            fraction = (seconds - previous.seconds) / elapsed
            flight.recovered.append({
                'frame_index': frame, 'xy_px': [a + (b - a) * fraction for a, b in zip(previous.xy, sample.xy)],
                'provenance': 'interpolated', 'bracket_seconds': elapsed,
                'gap_fraction_of_limit': min(1., elapsed / self.config.max_observation_gap_seconds),
            })
        flight.pending_gap.clear()
        return True

    def _observed_turn(self, run: _ContactRun, player: _Player | None, sample: _BallSample) -> float | None:
        config = self.config
        if (player is None or run.approach is None or run.last.frame != sample.frame - 1
                or run.first_contact.distance > config.one_touch_distance
                or math.hypot(*run.approach) <= config.acquisition_distance):
            return None
        after = player.offset(sample, run.contact.coordinate_space, self._pitch_scale)
        if after is None:
            return None
        incoming = tuple(a - b for a, b in zip(run.first_contact.relative_offset, run.approach))
        outgoing = tuple(a - b for a, b in zip(after, run.contact.relative_offset))
        first_speed = math.hypot(*incoming) / run.approach_seconds
        last_speed = math.hypot(*outgoing) / (sample.seconds - run.last.seconds)
        if min(first_speed, last_speed) < config.one_touch_min_speed:
            return None
        cosine = sum(a * b for a, b in zip(incoming, outgoing)) / (math.hypot(*incoming) * math.hypot(*outgoing))
        return math.degrees(math.acos(max(-1., min(1., cosine))))

    def _complete(self, flight: _Flight, unresolved_reason: str | None = None,
                  last_sample: _BallSample | None = None, *, confirmation: _BallSample | None = None) -> dict:
        source = flight.source
        receiver = flight.receiver if unresolved_reason is None else None
        source_team = source.team_at_endpoint()
        receiver_team = receiver.team_at_endpoint(at_reception=True) if receiver is not None else None
        if source_team is None or receiver_team is None:
            outcome = classification = 'unclassified_transfer'
            fields = 'unclassified_transfers_from', 'unclassified_transfers_to'
        elif source_team == receiver_team:
            outcome, classification = 'completed_pass', 'likely_successful_pass'
            fields = 'detected_passes', 'received_passes'
        else:
            outcome, classification = 'interception', 'possible_turnover'
            fields = 'possible_turnovers_from', 'possible_turnovers_to'
        for run, team, field_name in zip((source, receiver), (source_team, receiver_team), fields):
            if run is None:
                continue
            counts = self._players.setdefault(run.contact.key, _event_counts())
            counts[field_name] += 1
            if team is not None:
                self._teams[team][field_name] += 1
            if field_name == 'detected_passes':
                counts['completed_passes'] += 1
                self._teams[team]['completed_passes'] += 1
            elif field_name == 'possible_turnovers_to':
                counts['interceptions'] += 1
                self._teams[team]['interceptions'] += 1
        release = flight.travel[0][0]
        reception = receiver.first if receiver is not None else None
        confirmation = confirmation or (receiver.last if receiver is not None else last_sample)
        trajectory = [source.last, *(mid for mid, _ in flight.travel), reception or confirmation]
        event = {
            'event_id': len(self._events) + 1, 'classification': classification, 'outcome': outcome,
            'segment': source.contact.key[0], 'source': {**source.contact.identity(), 'team': source_team},
            'receiver': {**receiver.contact.identity(), 'team': receiver_team} if receiver is not None else None,
            'release_frame': release.frame, 'reception_frame': reception.frame if reception else None,
            'confirmation_frame': confirmation.frame, 'confirmation_timestamp_seconds': confirmation.seconds,
            'release_timestamp_seconds': release.seconds,
            'reception_timestamp_seconds': reception.seconds if reception else None,
            'duration_seconds': reception.seconds - release.seconds if reception else None,
            'observed_travel_samples': len(flight.travel), 'max_observation_gap_seconds': flight.max_gap,
            'evidence': {
                'source_contact_frame': source.last.frame, 'source_contact_distance': source.contact.distance,
                'reception_contact_distance': receiver.first_contact.distance if receiver is not None else None,
                'source_possession_confirmed': source.possession_confirmed,
                'receiver_possession_confirmed': receiver is not None and receiver.possession_confirmed,
                'source_contact_signal': source.signal,
                'receiver_contact_signal': receiver.signal if receiver is not None else None,
                'source_contact_space': source.contact.coordinate_space,
                'reception_contact_space': receiver.first_contact.coordinate_space if receiver is not None else None,
                'reception_turn_degrees': receiver.turn_degrees if receiver is not None else None,
                'travel_coordinate_space': 'pitch' if flight.pitch_scale and flight.pitch_continuous else 'image',
                'estimated_trajectory': flight.recovered,
                'unclassified_reason': unresolved_reason or ('unknown_or_conflicting_team'
                                                            if outcome == 'unclassified_transfer' else None),
                'source_relative_travel': flight.relative_travel, 'image_travel': flight.image_travel,
                'observed_relative_motion': flight.observed_relative_motion,
                'observed_image_motion': flight.observed_image_motion,
                'bridged_missing_ball': flight.bridged_ball_gap,
                'bridged_missing_source': flight.bridged_source_gap,
                'source_left_after_reception': flight.source_left_after_reception,
                'observed_trajectory': [{'frame_index': point.frame, 'xy_px': list(point.xy)} for point in trajectory],
            },
        }
        self._events.append(event)
        self._counts[classification] += 1
        self._contact = receiver
        self._flight = None
        return event

    def _frame_output(self, event: dict | None) -> dict:
        return {'events': [event] if event is not None else [], 'rejection_reason': self._latest_rejection,
                'running': self.totals()}

    def totals(self) -> dict:
        return {
            'detected_transfers': len(self._events), 'likely_successful_passes': self._counts['likely_successful_pass'],
            'possible_turnovers': self._counts['possible_turnover'],
            'completed_passes': self._counts['likely_successful_pass'],
            'interceptions': self._counts['possible_turnover'],
            'unclassified_transfers': self._counts['unclassified_transfer'],
            'rejected_candidates': sum(self._rejections.values()), 'frames': self._frames,
            'observed_ball_frames': self._observed_frames, 'usable_ball_frames': self._usable_frames,
            'observed_ball_coverage_pct': 100 * self._observed_frames / self._frames if self._frames else None,
            'analyzed_duration_seconds': self._analyzed_seconds,
            'teams': [{'team': team, **counts} for team, counts in self._teams.items()],
        }

    def finish(self) -> dict:
        """Close an unfinished flight and produce the final event and track lists."""
        self._reject('clip_end')
        return {**self.totals(), 'rejection_reasons': dict(self._rejections), 'events': self._events.copy(),
                'tracks': [{'segment': segment, 'class_id': class_id, 'track_id': track_id, **counts}
                           for (segment, class_id, track_id), counts in sorted(self._players.items())]}
