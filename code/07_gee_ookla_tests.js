// =============================================================================
// 07_gee_ookla_tests.js  (Google Earth Engine Code Editor)
// Independent coverage evidence:
// every Ookla Speedtest MOBILE tile with >= 1 test, all quarters 2019-2024,
// aggregated to the 1 km analysis grid (EPSG:32637) for Ethiopia.
// Output -> Drive/ETH_towers/ETH_ookla_mobile_tests_2019_2024_1km.tif
// Put the file in K:/ETH TOWERS/ETH_towers/ and section S9 of
// 08_main_analysis.R picks it up automatically.
// Source: Ookla Open Data via the awesome-gee-community-catalog
// (projects/sat-io/open-datasets/network/raster_tiles/performance_mobile_tiles)
// =============================================================================

var eth = ee.FeatureCollection('FAO/GAUL/2015/level0')
            .filter(ee.Filter.eq('ADM0_NAME', 'Ethiopia'));

var col = ee.ImageCollection(
  'projects/sat-io/open-datasets/network/raster_tiles/performance_mobile_tiles');

// --- sanity checks: look at the Console before exporting ---
print('Images in collection:', col.size());
print('Band names of first image:', col.first().bandNames());

var nativeProj = col.first().select('tests').projection();

// tests summed over all quarters; n_quarters = quarters with >= 1 test
var tests = col.select('tests')
  .map(function (img) { return img.unmask(0); })
  .sum().rename('tests');
var nq = col.select('tests')
  .map(function (img) { return img.gt(0).unmask(0); })
  .sum().rename('n_quarters');

var out = tests.addBands(nq)
  .setDefaultProjection(nativeProj)
  .reduceResolution({reducer: ee.Reducer.max(), maxPixels: 1024})
  .reproject({crs: 'EPSG:32637', scale: 1000})
  .clip(eth);

Map.centerObject(eth, 6);
Map.addLayer(out.select('tests').selfMask(), {min: 1, max: 200, palette: ['yellow', 'red']},
             'Ookla mobile tests 2019-2024');

Export.image.toDrive({
  image: out.toFloat(),
  description: 'ETH_ookla_mobile_tests_2019_2024_1km',
  fileNamePrefix: 'ETH_ookla_mobile_tests_2019_2024_1km',
  folder: 'ETH_towers',
  region: eth.geometry().bounds(),
  crs: 'EPSG:32637',
  scale: 1000,
  maxPixels: 1e10
});
