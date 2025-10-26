function clamp(v){ return isNaN(v)? 0 : v; }

function classifyAQI(aqi){
  if (aqi <= 100) return 'Good';
  if (aqi <= 200) return 'Moderate';
  return 'Unhealthy';
}

function predict(){
  const t = clamp(parseFloat(document.getElementById('temp').value));
  const no2 = clamp(parseFloat(document.getElementById('no2').value));
  const pm25 = clamp(parseFloat(document.getElementById('pm25').value));
  const co = clamp(parseFloat(document.getElementById('co').value));
  const o3 = clamp(parseFloat(document.getElementById('o3').value));
  const benzene = clamp(parseFloat(document.getElementById('benzene').value));

  const linear_regression_aqi = (0.40 * pm25) + (0.20 * no2) + (0.30 * co) + (0.07 * o3) + (0.03 * t);
  const random_forest_aqi = (0.45 * pm25) + (0.30 * no2) + (0.15 * co) + (0.07 * o3) + (0.03 * benzene);

  const lr = Number(linear_regression_aqi.toFixed(2));
  const rf = Number(random_forest_aqi.toFixed(2));

  const result = {
    predictions: {
      linear_regression_aqi: lr,
      random_forest_aqi: rf
    },
    classification: {
      linear_regression_class: classifyAQI(lr),
      random_forest_class: classifyAQI(rf)
    }
  };

  const out = document.getElementById('output');
  const outPre = document.getElementById('outputPre');
  out.style.display = 'block';
  outPre.textContent = JSON.stringify(result, null, 2);
}

document.getElementById('predictBtn').addEventListener('click', predict);
