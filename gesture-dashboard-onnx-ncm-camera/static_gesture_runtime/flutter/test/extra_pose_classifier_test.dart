import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:static_gesture_runtime/src/command_controller.dart';
import 'package:static_gesture_runtime/src/extra_pose_classifier.dart';
import 'package:static_gesture_runtime/src/geometry_policy.dart';
import 'package:static_gesture_runtime/src/runtime_api.dart';

class _OriginalModel implements StaticGestureClassifier {
  _OriginalModel({this.label = 'left', this.knownMass = 0});

  final String label;
  final double knownMass;
  var _ready = false;
  @override
  bool get isInitialized => _ready;

  @override
  Future<void> initialize() async => _ready = true;

  @override
  Future<void> close() async => _ready = false;

  @override
  Future<StaticClassifierOutput> predict(Float32List features) async =>
      StaticClassifierOutput(probabilities: [
        for (final known in staticGestureLabels) known == label ? 1 : 0
      ], knownMass: knownMass);
}

List<List<double>> _points(Object? raw) => [
      for (final point in raw as List)
        [for (final coordinate in point as List) (coordinate as num).toDouble()]
    ];

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  final fixture = jsonDecode(
          File('../validation/extra_pose_reference.json').readAsStringSync())
      as Map;
  final cases = (fixture['cases'] as List).cast<Map>();

  test('HaGRID pose scores and screen angle decisions match Python', () async {
    final classifier = await ExtraPoseClassifier.load();
    for (final row in cases) {
      final world = row['world'];
      final result = classifier.match(
          _points(row['image']),
          (row['width'] as num).toDouble(),
          (row['height'] as num).toDouble(),
          world == null ? null : _points(world));
      expect(result?.accepted == true ? result!.label : null, row['label'],
          reason: row['name'] as String);
      if (row['blocked_motion'] == true) {
        expect(result?.label, 'no_gesture', reason: row['name'] as String);
      }
      if (result != null) {
        expect(result.confidence, closeTo(row['score'] as num, .00002),
            reason: row['name'] as String);
      }
    }
  });

  test('one original-model frame cannot interrupt a new pose', () {
    final controller = StaticCommandController();
    expect(
      controller
          .process(
            label: 'progress_bar_backward',
            confidence: .99,
            margin: .9,
            timestampMs: 0,
            minimumHoldMs: 180,
          )
          .emit,
      isFalse,
    );
    expect(
      controller
          .process(
            label: 'like',
            confidence: 1,
            margin: 1,
            timestampMs: 100,
          )
          .emit,
      isFalse,
    );
    expect(
      controller
          .process(
            label: 'like',
            confidence: 1,
            margin: 1,
            timestampMs: 200,
          )
          .emit,
      isTrue,
    );
  });

  for (final label in staticExtraGestureActions.keys) {
    test('confirms $label once through the normal runtime', () async {
      final row = cases.firstWhere((example) => example['label'] == label);
      final hand = StaticGestureHand(
        hand: StaticPhysicalHand.right,
        normalizedLandmarks: _points(row['image']),
        handednessConfidence: .99,
      );
      final commands = <StaticGestureCommand>[];
      final runtime = StaticGestureRuntimeApi(
        classifier: _OriginalModel(),
        enableExtraGestures: true,
        onCommand: commands.add,
      );
      addTearDown(runtime.close);
      await runtime.initialize();
      for (var i = 0; i < 6; i++) {
        final result = await runtime.processFrame(StaticGestureFrame(
          timestampMs: i * 100,
          frameWidth: (row['width'] as num).toDouble(),
          frameHeight: (row['height'] as num).toDouble(),
          hands: [hand],
        ));
        expect(result?.hands.single.geometry.label, label);
        expect(result?.command?.label, i == 2 ? label : null);
      }
      expect(commands.single.action, staticGestureActions[label]);
    });
  }

  for (final (fixture, original, expected) in [
    ('camera gun right', 'left', 'progress_bar_backward'),
    ('same camera gun reflected left', 'right', 'progress_bar_forward'),
    ('same camera gun turned upright waits', 'up', null),
    ('Three pointing down with dorsal view', 'down', 'decrease_brightness'),
    ('legacy left', 'left', 'left'),
    ('legacy left', 'right', 'right'),
  ]) {
    test('$fixture is independent of original $original', () async {
      final row = cases.firstWhere((example) => example['name'] == fixture);
      final hand = StaticGestureHand(
        hand: row['side'] == 'Left'
            ? StaticPhysicalHand.left
            : StaticPhysicalHand.right,
        normalizedLandmarks: _points(row['image']),
        worldLandmarks: row['world'] == null ? null : _points(row['world']),
        handednessConfidence: .99,
      );
      final commands = <StaticGestureCommand>[];
      final runtime = StaticGestureRuntimeApi(
        classifier: _OriginalModel(label: original, knownMass: 1),
        geometryEvaluator: ({
          required List<double> probabilities,
          required double knownMass,
          required List<List<double>> normalizedLandmarks,
          required String physicalHand,
          required double handednessConfidence,
          required double width,
          required double height,
          List<List<double>>? worldLandmarks,
          String? preferredDirection,
        }) =>
            StaticGeometryDecision(
          label: original,
          accepted: true,
          confidence: 1,
          margin: 1,
          minimumHoldMs: 0,
          reason: 'original classifier is confident',
        ),
        enableExtraGestures: true,
        onCommand: commands.add,
      );
      addTearDown(runtime.close);
      await runtime.initialize();
      for (var i = 0; i < 6; i++) {
        final result = await runtime.processFrame(StaticGestureFrame(
          timestampMs: i * 100,
          frameWidth: (row['width'] as num).toDouble(),
          frameHeight: (row['height'] as num).toDouble(),
          hands: [hand],
        ));
        expect(result?.hands.single.geometry.label, expected ?? 'no_gesture');
      }
      expect(commands.map((event) => event.label),
          expected == null ? [] : [expected]);
    });
  }
}
