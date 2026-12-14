import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import '../tool/check_geometry_parity.dart';
import '../lib/src/feature_extractor.dart';
import '../lib/src/geometry_policy.dart';

void main() {
  test('76 features and static geometry match the Python reference cases', () {
    final result = checkGeometryParity('../validation/python_reference.json');
    expect(result['passed'], isTrue,
        reason: '${Map.of(result)..remove('failures')}');
  });

  test('Peace accepts the same finger angle only with a relaxed thumb', () {
    final fixture =
        jsonDecode(File('../validation/python_reference.json').readAsStringSync())
            as Map<String, dynamic>;
    final row = (fixture['geometry_cases'] as List)
        .cast<Map<String, dynamic>>()
        .firstWhere((value) => value['id'] == 1024);
    final shape = (row['image_shape'] as List).cast<int>();
    final width = shape[1].toDouble();
    final height = shape[0].toDouble();
    final points = (row['landmarks'] as List)
        .map((value) => (value as List).map((n) => (n as num).toDouble()).toList())
        .toList();
    final probabilities = List<double>.filled(13, 0)..[10] = 1;

    StaticGeometryDecision evaluate() => StaticGeometryPolicy.evaluate(
          probabilities: probabilities,
          knownMass: 1,
          normalizedLandmarks: points,
          physicalHand: 'right',
          handednessConfidence: 1,
          width: width,
          height: height,
        );

    expect(evaluate().label, 'peace');
    final dx = points[5][0] - points[17][0];
    final dy = points[5][1] - points[17][1];
    final side = math.sqrt(math.pow(dx * width, 2) + math.pow(dy * height, 2));
    final palm = math.sqrt(math.pow((points[9][0] - points[0][0]) * width, 2) +
        math.pow((points[9][1] - points[0][1]) * height, 2));
    for (var i = 2; i <= 4; i++) {
      final amount = .30 * (i - 2) * palm / side;
      points[i] = [points[5][0] + amount * dx, points[5][1] + amount * dy];
    }
    final rejected = evaluate();
    expect(rejected.label, 'no_gesture');
    expect(rejected.reason, 'peace requires a relaxed or folded thumb');
  });

  test('invalid inputs cannot qualify as a command', () {
    final result = StaticGeometryPolicy.evaluate(
        probabilities: List.filled(13, double.nan),
        knownMass: 1,
        normalizedLandmarks: const [],
        physicalHand: 'left',
        handednessConfidence: 1,
        width: 640,
        height: 480);
    expect(result.accepted, isFalse);
    expect(result.label, 'no_gesture');
    expect(
        () => StaticFeatureExtractor.extract(const []), throwsFormatException);
  });
}
