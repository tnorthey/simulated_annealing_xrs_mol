function target_traj_surf_plot(datfile, outfile, cmin, cmax, show_colorbar)
  % %DeltaI(q,t) surface of a target trajectory, as fitted by SA.
  %
  % datfile: 81 x 76 matrix of %DeltaI = 100 (I(q,t) / I_ref(q) - 1), with I_ref the
  %          IAM (incl. Compton) of the ground-state reference xyz/chd_reference.xyz,
  %          on q = 0..8 1/A (81 points) and t = 0..200 fs (76 frames, 2.67 fs).
  %          Written by scripts/python/target_traj_pcd_map.py.
  % View and plot-box aspect match the published panels (view(-70, 28),
  % pbaspect([0.95 1 0.27]), axes laid out with a top colour bar).
  pcd = load(datfile, '-ascii');
  q = linspace(0, 8, 81);
  t = linspace(0, 200, 76);
  figure('visible', 'off');
  surf(t, q, pcd(1:81, :));
  xlabel('t (fs)');
  ylabel('q (Å^{-1})');
  zlabel('%ΔI(q,t)');
  caxis([cmin cmax]);
  zlim([-35 60]);
  colormap default;
  shading interp;
  view(-70, 28);
  pbaspect([0.95 1 0.27]);
  cb = colorbar('location', 'NorthOutside');
  if ~show_colorbar
    pos = get(gca, 'position');
    delete(cb);
    set(gca, 'position', pos);
  end
  print(outfile, '-dpng', '-r300');
  disp(sprintf('%s: min %.2f max %.2f', outfile, min(pcd(:)), max(pcd(:))));
end
