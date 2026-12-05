const classes = [
  ['healthy', 'Healthy', 7],
  ['early_blight', 'Early blight', 6],
  ['late_blight', 'Late blight', 6],
  ['septoria', 'Septoria leaf spot', 6]
];

export const fieldReferences = classes.flatMap(([label, title, count]) =>
  Array.from({length: count}, (_, index) => {
    const key = label + '-field-' + (index + 1);
    return {key, label, name: title + ' · Field ' + (index + 1),
      path: 'samples/field/' + key + '.jpg', training: false};
  })
);
