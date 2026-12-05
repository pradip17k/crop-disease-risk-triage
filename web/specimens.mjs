const photos = [['healthy', 'Healthy'], ['early', 'Early blight'], ['septoria', 'Septoria']];

export function specimens() {
  return `<figure class="specimens">
    <div class="specimen-strip">${photos.map(([key, label]) =>
      `<div><img src="samples/${key}.jpg" width="256" height="256" alt="Tomato leaf labelled ${label} by PlantVillage"><span>${label}</span></div>`
    ).join('')}</div>
    <figcaption><span>Dataset reference photos</span><a href="samples/credits.json">PlantVillage ↗</a></figcaption>
  </figure>`;
}
