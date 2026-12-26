import { buildHistoryCsv } from './History';

describe('buildHistoryCsv', () => {
  it('quotes fields, protects spreadsheet formulas, and exports newest entries first', () => {
    const csv = buildHistoryCsv([
      {
        filename: 'old, "scan".jpg',
        is_deepfake: false,
        confidence: 0.91,
        timestamp: '2026-01-01T00:00:00Z',
        processing_time_ms: 120,
      },
      {
        filename: '=HYPERLINK("https://example.com")',
        is_deepfake: true,
        confidence: 0.75,
        timestamp: '2026-01-02T00:00:00Z',
        processing_time_ms: 240,
        frame_analysis: { analyzed_frames: 8 },
      },
    ]);

    expect(csv).toBe([
      '"Filename","Verdict","Confidence","Detected at","Processing time (ms)","Analyzed frames"',
      `"'=HYPERLINK(""https://example.com"")","Deepfake","75.0%","2026-01-02T00:00:00Z","240","8"`,
      '"old, ""scan"".jpg","Authentic","91.0%","2026-01-01T00:00:00Z","120",""',
    ].join('\r\n'));
  });
});
