import 'dart:convert';
import 'dart:math' as math;

import 'package:flutter/services.dart';

import 'geometry_policy.dart';

/// The same HaGRID landmark model used by the Python runtime.
class ExtraPoseClassifier {
  ExtraPoseClassifier._(this._original, this._refinement, this._participant);

  static const _asset =
      'packages/static_gesture_runtime/assets/models/gesture_extra_poses.json';
  static const _poses = ['other', 'three_gun', 'three', 'call', 'three3'];
  static const _refinedPoses = ['other', 'three_gun', 'three'];
  static const _featureCount = 31;
  static const _pairs = [
    (4, 5),
    (4, 8),
    (4, 12),
    (4, 16),
    (4, 20),
    (4, 17),
    (8, 12),
    (12, 16),
    (16, 20),
    (8, 20),
    (8, 16),
  ];
  static const _extendedFingers = [
    [true, true, false, false],
    [true, true, true, false],
    [false, false, false, true],
    [true, true, false, true],
  ];
  final _PoseHead _original;
  final _PoseHead? _refinement;
  final _PoseHead? _participant;

  static Future<ExtraPoseClassifier> load() async =>
      decode(await rootBundle.loadString(_asset));

  static ExtraPoseClassifier decode(String source) {
    final data = jsonDecode(source) as Map<String, dynamic>;
    final refined = data['seek_and_brightness_down'] as Map<String, dynamic>?;
    final participant = data['participant_refinement'] as Map<String, dynamic>?;
    return ExtraPoseClassifier._(_PoseHead.decode(data, _poses),
        refined == null ? null : _PoseHead.decode(refined, _refinedPoses),
        participant == null ? null : _PoseHead.decode(participant, _refinedPoses));
  }

  StaticGeometryDecision? match(List<List<double>> landmarks, double width,
      double height, List<List<double>>? world,
      {bool allowOtherPoses = true}) {
    final pixels = [
      for (final p in landmarks) [p[0] * width, p[1] * height]
    ];
    // Image joints often describe the outline better around hidden knuckles.
    // Metric joints help with foreshortened fingers.
    final imageFeatures = _features(pixels);
    final imageRefined = _matchRefined(imageFeatures, pixels, null);
    if (imageRefined?.accepted == true) return imageRefined;
    if (imageRefined == null && allowOtherPoses) {
      final imageMatch = _matchOriginal(imageFeatures, pixels, null);
      if (imageMatch != null) return imageMatch;
    }
    if (world == null || _distance(world[9], world[0]) < 1e-6) {
      return imageRefined ??
          (allowOtherPoses ? _matchParticipant(imageFeatures, pixels, null) : null);
    }
    final worldFeatures = _features(world);
    final worldRefined = _matchRefined(worldFeatures, pixels, world);
    if (worldRefined != null &&
        (imageRefined == null ||
            worldRefined.diagnostics['extra_pose'] ==
                imageRefined.diagnostics['extra_pose'])) {
      return worldRefined;
    }
    if (imageRefined != null) return imageRefined;
    if (!allowOtherPoses) return null;
    return _matchOriginal(worldFeatures, pixels, world) ??
        _matchParticipant(imageFeatures, pixels, null) ??
        _matchParticipant(worldFeatures, pixels, world, imageFeatures);
  }

  StaticGeometryDecision? _matchParticipant(List<double> features,
      List<List<double>> pixels, List<List<double>>? world,
      [List<double>? imageFeatures]) {
    final match = _participant?.match(
        features, _participantCandidates(features, imageFeatures));
    if (match == null) return null;
    final label = _command(match.pose, pixels, world);
    return label == null ? null : _decision(label, match);
  }

  StaticGeometryDecision? _matchRefined(List<double> features,
      List<List<double>> pixels, List<List<double>>? world) {
    final match = _refinement?.match(features, _refinedCandidates(features));
    if (match == null) return null;
    final label = _command(match.pose, pixels, world);
    if (match.pose == 'three_gun') {
      return _decision(label ?? 'no_gesture', match);
    }
    return label == 'decrease_brightness' ? _decision(label!, match) : null;
  }

  StaticGeometryDecision? _matchOriginal(List<double> features,
      List<List<double>> pixels, List<List<double>>? world) {
    final match = _original.match(features, _shapeCandidates(features));
    if (match == null) return null;
    final label = _command(match.pose, pixels, world);
    if (label == null) return null;
    if (_refinement != null &&
        (match.pose == 'three_gun' || label == 'decrease_brightness')) {
      return null;
    }
    return _decision(label, match);
  }

  static StaticGeometryDecision _decision(String label, _PoseMatch match) {
    final accepted = label != 'no_gesture';
    return StaticGeometryDecision(
      label: label,
      accepted: accepted,
      confidence: match.confidence,
      margin: match.margin,
      minimumHoldMs: 180,
      knownMass: accepted ? match.confidence : 0,
      reason: accepted
          ? 'HaGRID ${match.pose} pose qualified'
          : 'HaGRID Gun needs a clear horizontal direction',
      diagnostics: {'resolved_label': label, 'extra_pose': match.pose},
    );
  }

  static List<double> _features(List<List<double>> points) {
    final wrist = points[0];
    final scale = math.max(_distance(points[9], wrist), 1e-8);
    final result = List<double>.filled(_featureCount, 0);
    for (var finger = 0; finger < 5; finger++) {
      final base = 1 + 4 * finger;
      final a = points[base], b = points[base + 1];
      final c = points[base + 2], d = points[base + 3];
      final chord = _distance(a, d);
      final second = _distance(b, c), third = _distance(c, d);
      result[finger] = chord / math.max(_distance(a, b) + second + third, 1e-8);
      result[5 + finger] = chord / scale;
      result[10 + finger] = (_distance(d, wrist) - _distance(a, wrist)) / scale;
      var distalDot = 0.0;
      for (var axis = 0; axis < b.length; axis++) {
        distalDot += (c[axis] - b[axis]) * (d[axis] - c[axis]);
      }
      result[15 + finger] = distalDot / math.max(second * third, 1e-8);
    }
    for (var i = 0; i < _pairs.length; i++) {
      final (a, b) = _pairs[i];
      result[20 + i] = _distance(points[a], points[b]) / scale;
    }
    return result;
  }

  static List<bool> _shapeCandidates(List<double> features) {
    final extended = <bool>[], folded = <bool>[];
    for (var i = 1; i < 5; i++) {
      final straight = features[i], reach = features[5 + i];
      final gain = features[10 + i];
      extended.add(straight >= .83 && reach >= .38 && gain >= .14);
      folded.add(straight <= .82 || reach <= .34 || gain <= .13);
    }
    final result = [
      for (final pose in _extendedFingers)
        List.generate(4, (i) => pose[i] ? extended[i] : folded[i])
            .every((match) => match),
    ];
    result[0] = result[0] && features[0] >= .81 && features[20] >= .49;
    result[2] = result[2] &&
        features[0] >= .81 &&
        features[20] >= .27 &&
        features[24] >= .98 &&
        features[9] >= .60 &&
        features[14] >= .58;
    return result;
  }

  static List<bool> _refinedCandidates(List<double> features) {
    bool longFinger(int i) =>
        features[i] >= .78 && features[5 + i] >= .34 && features[10 + i] >= .12;
    bool shortFinger(int i) =>
        features[i] <= .84 || features[5 + i] <= .34 || features[10 + i] <= .13;
    final foldedPinky = shortFinger(4) ||
        (features[14] <= .48 * features[13] &&
            features[9] <= .86 * features[8]);
    final pair = longFinger(1) && longFinger(2) && foldedPinky;
    return [
      pair &&
          shortFinger(3) &&
          features[0] >= .78 &&
          features[20] >= .43 &&
          features[25] >= .54,
      pair && longFinger(3),
    ];
  }

  static List<bool> _participantCandidates(
      List<double> features, List<double>? imageFeatures) {
    final candidates = _refinedCandidates(features);
    bool threeLong(List<double> view) => [1, 2, 3].every(
        (i) => view[i] >= .76 && view[5 + i] >= .33 && view[10 + i] >= .11);
    final pinkyShort = features[4] <= .84 ||
        (features[9] <= .76 * features[8] &&
            features[14] <= .74 * features[13]);
    final metricPinkyShort = features[4] <= .89 ||
        (features[9] <= .80 * features[8] &&
            features[14] <= .74 * features[13]) ||
        (features[9] <= .88 * features[8] && features[14] <= 0);
    candidates[1] = (threeLong(features) && pinkyShort) ||
        (imageFeatures != null && threeLong(imageFeatures) && metricPinkyShort);
    return candidates;
  }

  String? _command(
      String pose, List<List<double>> pixels, List<List<double>>? world) {
    if (pose == 'call') return 'mute_unmute';
    final scale = math.max(_distance(pixels[0], pixels[9]), 1e-8);
    final wrist = pixels[0];
    final palm = (
      x: (pixels[5][0] + pixels[9][0] + pixels[13][0] + pixels[17][0]) / 4 -
          wrist[0],
      y: (pixels[5][1] + pixels[9][1] + pixels[13][1] + pixels[17][1]) / 4 -
          wrist[1]
    );
    if (pose == 'three3') {
      final tilt = (math.atan2(palm.x, -palm.y) * 180 / math.pi).abs();
      return _length(palm.x, palm.y) > 1e-8 &&
              tilt <= StaticGeometryPolicy.openPalmMaxTilt + .0001
          ? 'stop_holder_movement'
          : null;
    }
    final dx = pixels[8][0] - pixels[5][0], dy = pixels[8][1] - pixels[5][1];
    final mx = pixels[12][0] - pixels[9][0], my = pixels[12][1] - pixels[9][1];
    if (pose == 'three_gun') {
      final index = _length(dx, dy), middle = _length(mx, my);
      if (index < .18 * scale ||
          dx.abs() < StaticGeometryPolicy.directionAxisDominance * index) {
        return null;
      }
      if (middle >= .18 * scale) {
        if (dx * mx + dy * my < .65 * index * middle) return null;
      } else if (world == null || _refinement == null) {
        return null;
      } else {
        final x = world[8][0] - world[5][0], y = world[8][1] - world[5][1];
        final z = world[8][2] - world[5][2];
        final windex = _distance(world[8], world[5]);
        final wmiddle = _distance(world[12], world[9]);
        final dot = x * (world[12][0] - world[9][0]) +
            y * (world[12][1] - world[9][1]) +
            z * (world[12][2] - world[9][2]);
        if (_length(x, y) < .20 * windex || dot < .70 * windex * wmiddle) {
          return null;
        }
      }
      return dx < 0 ? 'progress_bar_forward' : 'progress_bar_backward';
    }
    var x = (dx + mx + pixels[16][0] - pixels[13][0]) / 3;
    var y = (dy + my + pixels[16][1] - pixels[13][1]) / 3;
    if (world != null && _length(x, y) < .25 * scale) {
      x = palm.x;
      y = palm.y;
    }
    final length = _length(x, y);
    if (length < .18 * scale ||
        y.abs() < StaticGeometryPolicy.directionAxisDominance * length) {
      return null;
    }
    return y < 0 ? 'increase_brightness' : 'decrease_brightness';
  }

  static double _length(double x, double y) => math.sqrt(x * x + y * y);

  static double _distance(List<double> a, List<double> b) {
    final x = a[0] - b[0], y = a[1] - b[1];
    final z = a.length == 3 ? a[2] - b[2] : 0.0;
    return math.sqrt(x * x + y * y + z * z);
  }
}

typedef _PoseMatch = ({String pose, double confidence, double margin});

class _PoseHead {
  _PoseHead._(this._poses, this._hidden, this._hiddenBias, this._output,
      this._outputBias, this._thresholds);

  final List<String> _poses;
  final List<List<double>> _hidden, _output;
  final List<double> _hiddenBias, _outputBias, _thresholds;

  static _PoseHead decode(Map<String, dynamic> data, List<String> expected) {
    List<double> vector(Object? value) =>
        (value as List).map((x) => (x as num).toDouble()).toList();
    List<List<double>> matrix(Object? value) =>
        (value as List).map(vector).toList();
    final poses = data['pose_classes'] as List;
    final hidden = matrix(data['hidden']);
    final hiddenBias = vector(data['hidden_bias']);
    final output = matrix(data['output']);
    final outputBias = vector(data['output_bias']);
    final thresholds = vector(data['thresholds']);
    final width = hiddenBias.length;
    bool valid(List<double> values, int length) =>
        values.length == length && values.every((v) => v.isFinite);
    if (data['schema_version'] != 1 ||
        poses.length != expected.length ||
        !List.generate(expected.length, (i) => poses[i] == expected[i])
            .every((same) => same) ||
        width < 1 ||
        width > 64 ||
        hidden.length != ExtraPoseClassifier._featureCount ||
        hidden.any((row) => !valid(row, width)) ||
        !valid(hiddenBias, width) ||
        output.length != width ||
        output.any((row) => !valid(row, expected.length)) ||
        !valid(outputBias, expected.length) ||
        !valid(thresholds, expected.length - 1) ||
        thresholds.any((value) => value < .75 || value > 1)) {
      throw const FormatException('Invalid HaGRID pose extension model');
    }
    return _PoseHead._(
        expected, hidden, hiddenBias, output, outputBias, thresholds);
  }

  _PoseMatch? match(List<double> features, List<bool> candidates) {
    if (!candidates.contains(true)) return null;
    final hidden = List<double>.of(_hiddenBias);
    for (var i = 0; i < features.length; i++) {
      for (var j = 0; j < hidden.length; j++) {
        hidden[j] += features[i] * _hidden[i][j];
      }
    }
    final scores = List<double>.of(_outputBias);
    for (var i = 0; i < hidden.length; i++) {
      if (hidden[i] <= 0) continue;
      for (var j = 0; j < scores.length; j++) {
        scores[j] += hidden[i] * _output[i][j];
      }
    }
    var top = 0;
    for (var i = 1; i < scores.length; i++) {
      if (scores[i] > scores[top]) top = i;
    }
    if (top == 0 || !candidates[top - 1]) return null;
    var denominator = 1.0;
    var runnerUp = 0.0;
    for (var i = 0; i < scores.length; i++) {
      if (i == top) continue;
      final value = math.exp(scores[i] - scores[top]);
      denominator += value;
      runnerUp = math.max(runnerUp, value);
    }
    final confidence = 1 / denominator;
    final margin = (1 - runnerUp) / denominator;
    if (confidence < _thresholds[top - 1] || margin < .30) return null;
    return (pose: _poses[top], confidence: confidence, margin: margin);
  }
}
