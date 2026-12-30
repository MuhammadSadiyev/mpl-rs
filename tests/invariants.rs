use mpl_rs::{
    Axes, AxesId, BarPlot, ColorbarSpec, Colormap, DataSeries, Error, Figure, FillBetweenPlot,
    ImageOrigin, ImagePlot, Interpolation, LegendLoc, Line2D, LogFormatter, LogLocator, LogScale,
    Normalize, PlotItem, RefLine, RefLineAxis, ResolvedColorbar, ResolvedItem, ResolvedLayout,
    ScaleKind, ScatterPlot, TextAnnotation, TextEngine,
};

fn assert_send_sync_static<T: Send + Sync + 'static>() {}

#[test]
fn public_api_types_are_send_sync_static() {
    assert_send_sync_static::<Figure>();
    assert_send_sync_static::<AxesId>();
    assert_send_sync_static::<Axes>();
    assert_send_sync_static::<Line2D>();
    assert_send_sync_static::<ScatterPlot>();
    assert_send_sync_static::<BarPlot>();
    assert_send_sync_static::<FillBetweenPlot>();
    assert_send_sync_static::<ImagePlot>();
    assert_send_sync_static::<Interpolation>();
    assert_send_sync_static::<ImageOrigin>();
    assert_send_sync_static::<ColorbarSpec>();
    assert_send_sync_static::<ResolvedColorbar>();
    assert_send_sync_static::<LegendLoc>();
    assert_send_sync_static::<RefLine>();
    assert_send_sync_static::<RefLineAxis>();
    assert_send_sync_static::<TextAnnotation>();
    assert_send_sync_static::<PlotItem>();
    assert_send_sync_static::<ResolvedItem>();
    assert_send_sync_static::<Colormap>();
    assert_send_sync_static::<Normalize>();
    assert_send_sync_static::<LogScale>();
    assert_send_sync_static::<ScaleKind>();
    assert_send_sync_static::<LogLocator>();
    assert_send_sync_static::<LogFormatter>();
    assert_send_sync_static::<TextEngine>();
    assert_send_sync_static::<ResolvedLayout>();
    assert_send_sync_static::<DataSeries>();
    #[cfg(feature = "pdf")]
    {
        assert_send_sync_static::<mpl_rs::PdfOptions>();
        assert_send_sync_static::<mpl_rs::PdfTextMode>();
    }
    #[cfg(feature = "raster")]
    {
        assert_send_sync_static::<mpl_rs::PngCompression>();
        assert_send_sync_static::<mpl_rs::PngOptions>();
    }
}

#[test]
fn try_axes_mut_rejects_foreign_figure_id_without_panic() {
    let mut fig_a = Figure::new();
    let mut fig_b = Figure::new();
    let ax_a = fig_a.add_subplot(1, 1, 1);

    let err = fig_b.try_axes_mut(ax_a).unwrap_err();
    assert!(matches!(err, Error::InvalidAxesId));
}

#[test]
fn try_add_subplot_validates_bounds() {
    let mut fig = Figure::new();
    assert!(matches!(
        fig.try_add_subplot(0, 1, 1),
        Err(Error::InvalidSubplot { .. })
    ));
    assert!(matches!(
        fig.try_add_subplot(1, 2, 0),
        Err(Error::InvalidSubplot { .. })
    ));
    assert!(matches!(
        fig.try_add_subplot(1, 2, 3),
        Err(Error::InvalidSubplot { .. })
    ));
}

#[cfg(feature = "bundled-font")]
mod layout_invariants {
    use mpl_rs::{Color, Error, Figure, LineStyle, TextEngine, compute_layout};

    #[test]
    fn dimension_mismatch_returns_error_not_panic() {
        let engine = TextEngine::bundled();
        let mut fig = Figure::new();
        let ax = fig.add_subplot(1, 1, 1);
        fig.with_axes(ax, |ax| {
            ax.plot([0.0, 1.0, 2.0], [10.0, 20.0]);
        });
        assert!(matches!(
            compute_layout(&fig, &engine),
            Err(Error::DimensionMismatch { x_len: 3, y_len: 2 })
        ));
    }

    #[test]
    fn autoscale_edge_cases_never_produce_nan_or_panic() {
        let engine = TextEngine::bundled();

        type AutoscaleCase<'a> = (
            &'a str,
            Vec<f64>,
            Vec<f64>,
            Option<(f64, f64)>,
            Option<(f64, f64)>,
        );
        let cases: Vec<AutoscaleCase<'_>> = vec![
            ("empty", vec![], vec![], None, None),
            (
                "all_nan_inf",
                vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
                vec![f64::NAN, f64::NEG_INFINITY, f64::INFINITY],
                None,
                None,
            ),
            (
                "zero_span",
                vec![5.0, 5.0, 5.0],
                vec![5.0, 5.0, 5.0],
                None,
                None,
            ),
            (
                "inverted_limits",
                vec![0.0, 5.0, 10.0],
                vec![-5.0, 0.0, 5.0],
                Some((10.0, 0.0)),
                Some((5.0, -5.0)),
            ),
        ];

        for (name, x, y, xlim, ylim) in cases {
            let mut fig = Figure::new().size_inches(6.0, 4.0).dpi(100.0);
            let ax = fig.add_subplot(1, 1, 1);
            fig.with_axes(ax, |ax| {
                ax.plot(x, y);
                if let Some((x0, x1)) = xlim {
                    ax.set_xlim(x0, x1);
                }
                if let Some((y0, y1)) = ylim {
                    ax.set_ylim(y0, y1);
                }
                ax.set_title(name).set_xlabel("X").set_ylabel("Y");
            });

            let layout = compute_layout(&fig, &engine).expect(name);
            let rax = &layout.axes[0];
            assert!(rax.plot_bbox.is_valid(), "{name}: invalid plot_bbox");
            assert!(rax.viewport.x_lim.0.is_finite() && rax.viewport.x_lim.1.is_finite());
            assert!(rax.viewport.y_lim.0.is_finite() && rax.viewport.y_lim.1.is_finite());
            assert!(rax.viewport.x_lim.0 != rax.viewport.x_lim.1);
            assert!(rax.viewport.y_lim.0 != rax.viewport.y_lim.1);
            if let Some(expected_x) = xlim {
                assert_eq!(rax.viewport.x_lim, expected_x);
            }
            if let Some(expected_y) = ylim {
                assert_eq!(rax.viewport.y_lim, expected_y);
            }
        }
    }

    #[test]
    fn subplot_1x2_all_text_bboxes_are_pairwise_disjoint() {
        let engine = TextEngine::bundled();

        let x1: Vec<f64> = (0..120).map(|i| i as f64 * 0.1).collect();
        let y1: Vec<f64> = x1.iter().map(|&t| t.sin()).collect();
        let y2: Vec<f64> = x1
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                if (45..65).contains(&i) {
                    f64::NAN
                } else {
                    t.cos()
                }
            })
            .collect();

        // Large-offset data designed to trigger both X and Y `offset_text` ("+1e6").
        let x_off: Vec<f64> = (0..50).map(|i| 1_000_000.0 + i as f64 * 0.0001).collect();
        let y_off: Vec<f64> = (0..50)
            .map(|i| 1_000_000.0 + 0.0025 * (i as f64 * 0.2).sin() + 0.0025)
            .collect();

        let mut fig = Figure::new().size_inches(12.0, 5.0).dpi(120.0);
        let ax1 = fig.add_subplot(1, 2, 1);
        let ax2 = fig.add_subplot(1, 2, 2);

        fig.with_axes(ax1, |ax| {
            ax.plot(&x1, &y1).color(Color::TAB_BLUE).label("sin(x)");
            ax.plot(&x1, &y2)
                .color(Color::TAB_ORANGE)
                .linestyle(LineStyle::Dashed)
                .label("cos(x) + NaN");
            ax.set_title("NaN Gaps")
                .set_xlabel("Time (s)")
                .set_ylabel("Amplitude")
                .grid(true)
                .legend(true);
        });
        fig.with_axes(ax2, |ax| {
            ax.plot(x_off, y_off)
                .color(Color::TAB_GREEN)
                .label("offset series");
            ax.set_title("Large Offset")
                .set_xlabel("Timestamp")
                .set_ylabel("Value")
                .grid(true)
                .legend(true);
        });

        let layout = compute_layout(&fig, &engine).unwrap();
        assert!(
            layout.axes[1].x_offset_text.is_some(),
            "expected x_offset_text on large-offset subplot"
        );
        assert!(
            layout.axes[1].y_offset_text.is_some(),
            "expected y_offset_text on large-offset subplot"
        );

        let boxes = layout.all_text_bboxes(&engine);
        assert!(boxes.len() >= 15, "expected many labeled text boxes");

        for i in 0..boxes.len() {
            for j in (i + 1)..boxes.len() {
                let (ref name_a, box_a) = boxes[i];
                let (ref name_b, box_b) = boxes[j];
                assert!(
                    !box_a.intersects(box_b),
                    "text bbox collision between {name_a} ({box_a:?}) and {name_b} ({box_b:?})"
                );
            }
        }
    }

    #[test]
    fn log_scale_handles_non_positive_values_safely() {
        let engine = TextEngine::bundled();

        // All <= 0 values fall back to default positive range (0.1, 10.0) without panic/NaN.
        let mut fig_neg = Figure::new().size_inches(6.0, 4.0).dpi(100.0);
        let ax = fig_neg.add_subplot(1, 1, 1);
        fig_neg.with_axes(ax, |ax| {
            ax.plot([1.0, 2.0, 3.0], [-5.0, 0.0, -1.0]);
            ax.set_yscale_log();
        });
        let layout_neg = compute_layout(&fig_neg, &engine).unwrap();
        assert_eq!(layout_neg.axes[0].data_ylim, (0.1, 10.0));

        // Mixed <= 0 values split line cleanly into two subpaths.
        let mut fig_mix = Figure::new().size_inches(6.0, 4.0).dpi(100.0);
        let ax = fig_mix.add_subplot(1, 1, 1);
        fig_mix.with_axes(ax, |ax| {
            ax.plot([1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 10.0, 0.0, 100.0, 1000.0]);
            ax.set_yscale_log();
        });
        let layout_mix = compute_layout(&fig_mix, &engine).unwrap();
        if let mpl_rs::ResolvedItem::Path { ref path, .. } = layout_mix.axes[0].items[0] {
            let moves = path
                .cmds()
                .iter()
                .filter(|c| matches!(c, mpl_rs::PathCmd::MoveTo(_)))
                .count();
            assert_eq!(moves, 2, "log <= 0 must split line into 2 subpaths");
        } else {
            panic!("expected Path item");
        }
    }

    #[test]
    fn bar_and_barh_have_sticky_zero_edge() {
        let engine = TextEngine::bundled();

        let mut fig_v = Figure::new().size_inches(6.0, 4.0).dpi(100.0);
        let ax = fig_v.add_subplot(1, 1, 1);
        fig_v.with_axes(ax, |ax| {
            ax.bar([1.0, 2.0, 3.0], [10.0, 25.0, 15.0]);
        });
        let lv = compute_layout(&fig_v, &engine).unwrap();
        assert_eq!(lv.axes[0].data_ylim.0, 0.0);

        let mut fig_h = Figure::new().size_inches(6.0, 4.0).dpi(100.0);
        let ax = fig_h.add_subplot(1, 1, 1);
        fig_h.with_axes(ax, |ax| {
            ax.barh([1.0, 2.0, 3.0], [5.0, 12.0, 8.0]);
        });
        let lh = compute_layout(&fig_h, &engine).unwrap();
        assert_eq!(lh.axes[0].data_xlim.0, 0.0);
    }

    #[test]
    fn fill_between_splits_on_nan_into_two_closed_polygons() {
        let engine = TextEngine::bundled();
        let mut fig = Figure::new().size_inches(6.0, 4.0).dpi(100.0);
        let ax = fig.add_subplot(1, 1, 1);
        fig.with_axes(ax, |ax| {
            ax.fill_between(
                [0.0, 1.0, 2.0, 3.0, 4.0],
                [0.0, 0.5, f64::NAN, 0.5, 0.0],
                [1.0, 1.5, 1.0, 1.5, 1.0],
            );
        });
        let layout = compute_layout(&fig, &engine).unwrap();
        if let mpl_rs::ResolvedItem::Path { ref path, .. } = layout.axes[0].items[0] {
            let closes = path
                .cmds()
                .iter()
                .filter(|c| matches!(c, mpl_rs::PathCmd::Close))
                .count();
            assert_eq!(closes, 2);
        } else {
            panic!("expected Path item");
        }
    }

    #[test]
    fn histogram_density_via_axes_and_2x2_text_bboxes_disjoint() {
        use mpl_rs::{Bins, Colormap, Marker, compute_histogram};
        let engine = TextEngine::bundled();

        let data: Vec<f64> = (0..400)
            .map(|i| if i == 50 { f64::NAN } else { (i as f64) * 0.05 })
            .collect();
        let h = compute_histogram(&data, Bins::Auto, true);
        let area: f64 = h.heights.iter().map(|&v| v * h.bin_width).sum();
        assert!((area - 1.0).abs() < 1e-9);

        let mut fig = Figure::new().size_inches(12.0, 8.0).dpi(120.0);
        let a1 = fig.add_subplot(2, 2, 1);
        let a2 = fig.add_subplot(2, 2, 2);
        let a3 = fig.add_subplot(2, 2, 3);
        let a4 = fig.add_subplot(2, 2, 4);

        fig.with_axes(a1, |ax| {
            ax.plot([0.0, 1.0, 2.0, 3.0], [0.1, 1.0, 10.0, 100.0])
                .label("log");
            ax.set_yscale_log()
                .set_title("Log")
                .set_xlabel("X")
                .set_ylabel("Y")
                .legend(true);
        });
        fig.with_axes(a2, |ax| {
            ax.scatter([1.0, 2.0, 3.0], [2.0, 1.0, 3.0])
                .marker(Marker::Square)
                .values([0.0, 0.5, 1.0])
                .colormap(Colormap::plasma())
                .label("pts");
            ax.set_title("Scatter")
                .set_xlabel("X")
                .set_ylabel("Y")
                .legend(true);
        });
        fig.with_axes(a3, |ax| {
            ax.bar([1.0, 2.0, 3.0], [10.0, 20.0, 15.0]).label("bars");
            ax.set_title("Bar")
                .set_xlabel("Cat")
                .set_ylabel("Val")
                .legend(true);
        });
        fig.with_axes(a4, |ax| {
            ax.hist(&data, Bins::Auto, true).label("hist");
            ax.set_title("Hist")
                .set_xlabel("Z")
                .set_ylabel("Density")
                .legend(true);
        });

        let layout = compute_layout(&fig, &engine).unwrap();
        let boxes = layout.all_text_bboxes(&engine);
        for i in 0..boxes.len() {
            for j in (i + 1)..boxes.len() {
                let (ref na, ba) = boxes[i];
                let (ref nb, bb) = boxes[j];
                assert!(
                    !ba.intersects(bb),
                    "2x2 text collision between {na} ({ba:?}) and {nb} ({bb:?})"
                );
            }
        }
    }

    #[test]
    fn bar_and_barh_on_log_scale_draw_from_axis_floor_without_nan() {
        let engine = TextEngine::bundled();

        let mut fig_v = Figure::new().size_inches(6.0, 4.0).dpi(100.0);
        let ax = fig_v.add_subplot(1, 1, 1);
        fig_v.with_axes(ax, |ax| {
            ax.bar([1.0, 2.0, 3.0], [10.0, 100.0, 1000.0])
                .bottom_scalar(0.0);
            ax.set_yscale_log();
        });
        let lv = compute_layout(&fig_v, &engine).unwrap();
        assert!(lv.axes[0].data_ylim.0 > 0.0 && lv.axes[0].data_ylim.0 < 10.0);
        if let mpl_rs::ResolvedItem::Path { ref path, .. } = lv.axes[0].items[0] {
            let closes = path
                .cmds()
                .iter()
                .filter(|c| matches!(c, mpl_rs::PathCmd::Close))
                .count();
            assert_eq!(closes, 3, "all 3 vertical log bars must be emitted");
        } else {
            panic!("expected bar Path item");
        }

        let mut fig_h = Figure::new().size_inches(6.0, 4.0).dpi(100.0);
        let ax = fig_h.add_subplot(1, 1, 1);
        fig_h.with_axes(ax, |ax| {
            ax.barh([1.0, 2.0, 3.0], [5.0, 50.0, 500.0])
                .left_scalar(0.0);
            ax.set_xscale_log();
        });
        let lh = compute_layout(&fig_h, &engine).unwrap();
        assert!(lh.axes[0].data_xlim.0 > 0.0 && lh.axes[0].data_xlim.0 < 5.0);
        if let mpl_rs::ResolvedItem::Path { ref path, .. } = lh.axes[0].items[0] {
            let closes = path
                .cmds()
                .iter()
                .filter(|c| matches!(c, mpl_rs::PathCmd::Close))
                .count();
            assert_eq!(closes, 3, "all 3 horizontal log bars must be emitted");
        } else {
            panic!("expected barh Path item");
        }
    }

    #[test]
    fn hist_edge_cases_through_axes_layout_never_panic() {
        use mpl_rs::Bins;
        let engine = TextEngine::bundled();

        for data in [
            vec![],
            vec![3.0],
            vec![5.0, 5.0, 5.0],
            vec![5.0, 5.0, 5.0, 5.0, 5.0, 10.0],
        ] {
            let mut fig = Figure::new().size_inches(5.0, 3.5).dpi(100.0);
            let ax = fig.add_subplot(1, 1, 1);
            fig.with_axes(ax, |ax| {
                ax.hist(&data, Bins::Auto, true);
                ax.set_title("edge");
            });
            let layout = compute_layout(&fig, &engine).unwrap();
            assert!(layout.axes[0].plot_bbox.is_valid());
        }
    }

    #[test]
    fn colorbar_and_2x2_text_bboxes_are_pairwise_disjoint() {
        use mpl_rs::{Colormap, Normalize};
        let engine = TextEngine::bundled();
        let mut fig = Figure::new().size_inches(12.0, 8.0).dpi(120.0);

        let a1 = fig.add_subplot(2, 2, 1);
        let a2 = fig.add_subplot(2, 2, 2);
        let a3 = fig.add_subplot(2, 2, 3);
        let a4 = fig.add_subplot(2, 2, 4);

        let img_data: Vec<f64> = (0..16).map(|i| i as f64 - 8.0).collect();
        fig.with_axes(a1, |ax| {
            ax.imshow(img_data, 4, 4)
                .colormap(Colormap::coolwarm())
                .norm(Normalize::linear());
            ax.colorbar().label("Heat");
            ax.set_title("Map 1").set_xlabel("X").set_ylabel("Y");
        });
        fig.with_axes(a2, |ax| {
            ax.scatter([1.0, 2.0, 3.0], [3.0, 1.0, 2.0])
                .values([1.0, 10.0, 100.0])
                .colormap(Colormap::viridis())
                .norm(Normalize::log());
            ax.colorbar().label("Log Val");
            ax.set_title("Scatter 2").set_xlabel("X").set_ylabel("Y");
        });
        fig.with_axes(a3, |ax| {
            ax.plot([0.0, 1.0, 2.0], [1.0, 2.0, 3.0]);
            ax.set_title("Line 3").set_xlabel("X").set_ylabel("Y");
        });
        fig.with_axes(a4, |ax| {
            ax.bar([1.0, 2.0, 3.0], [4.0, 7.0, 5.0]);
            ax.set_title("Bar 4").set_xlabel("X").set_ylabel("Y");
        });

        let layout = compute_layout(&fig, &engine).unwrap();
        assert!(layout.axes[0].colorbar.is_some());
        assert!(layout.axes[1].colorbar.is_some());

        let boxes = layout.all_text_bboxes(&engine);
        assert!(boxes.iter().any(|(n, _)| n == "ax0.cb_label"));
        assert!(boxes.iter().any(|(n, _)| n == "ax1.cb_label"));

        for i in 0..boxes.len() {
            for j in (i + 1)..boxes.len() {
                let (ref na, ba) = boxes[i];
                let (ref nb, bb) = boxes[j];
                assert!(
                    !ba.intersects(bb),
                    "colorbar 2x2 collision between {na} ({ba:?}) and {nb} ({bb:?})"
                );
            }
        }
    }

    #[test]
    fn legend_loc_best_chooses_empty_corner() {
        use mpl_rs::LegendLoc;
        let engine = TextEngine::bundled();

        // Cluster data densely in UpperRight, UpperLeft, and LowerLeft corners so only LowerRight is empty.
        let mut x = Vec::new();
        let mut y = Vec::new();
        for &(cx, cy) in &[(0.15, 8.8), (8.2, 8.8), (0.15, 0.15)] {
            for i in 0..42 {
                x.push(cx + (i % 7) as f64 * 0.25);
                y.push(cy + (i / 7) as f64 * 0.2);
            }
        }

        let mut fig = Figure::new().size_inches(7.0, 5.0).dpi(100.0);
        let ax = fig.add_subplot(1, 1, 1);
        fig.with_axes(ax, |ax| {
            ax.scatter(x, y).label("clusters");
            ax.set_xlim(0.0, 10.0)
                .set_ylim(0.0, 10.0)
                .legend_loc(LegendLoc::Best);
        });

        let layout = compute_layout(&fig, &engine).unwrap();
        let pb = layout.axes[0].plot_bbox;
        let lb = layout.axes[0].legend.as_ref().unwrap().box_bbox;
        // Legend center must sit in the empty LowerRight quadrant.
        assert!(
            lb.center().x > pb.center().x && lb.center().y > pb.center().y,
            "expected LowerRight legend for empty corner, got lb={lb:?} inside pb={pb:?}"
        );
    }

    #[test]
    fn add_subplot_span_geometry_and_validation() {
        let engine = TextEngine::bundled();
        let mut fig = Figure::new().size_inches(12.0, 8.0).dpi(100.0);

        assert!(matches!(
            fig.try_add_subplot_span(2, 3, 1..1, 0..1),
            Err(Error::InvalidSubplotSpan { .. })
        ));
        assert!(matches!(
            fig.try_add_subplot_span(2, 3, 0..3, 0..1),
            Err(Error::InvalidSubplotSpan { .. })
        ));
        assert!(matches!(
            fig.try_add_subplot_span(2, 3, 0..1, 2..4),
            Err(Error::InvalidSubplotSpan { .. })
        ));

        let top = fig.add_subplot_span(2, 2, 0..1, 0..2);
        let bl = fig.add_subplot_span(2, 2, 1..2, 0..1);
        let br = fig.add_subplot_span(2, 2, 1..2, 1..2);

        for id in [top, bl, br] {
            fig.with_axes(id, |ax| {
                ax.plot([0.0, 1.0], [0.0, 1.0]);
            });
        }

        let layout = compute_layout(&fig, &engine).unwrap();
        let pt = layout.axes[0].plot_bbox;
        let pbl = layout.axes[1].plot_bbox;
        let pbr = layout.axes[2].plot_bbox;

        assert!((pt.x0 - pbl.x0).abs() < 1e-6);
        assert!((pt.x1 - pbr.x1).abs() < 1e-6);
        assert!(pt.width() > pbl.width() * 1.8);
        assert!(!pt.intersects(pbl) && !pt.intersects(pbr) && !pbl.intersects(pbr));
    }

    #[test]
    fn imshow_upper_and_lower_origin_orient_y_axis_correctly() {
        use mpl_rs::{ImageOrigin, Point2};
        let engine = TextEngine::bundled();
        let data = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]; // 3 rows x 2 cols

        let mut fig_upper = Figure::new().size_inches(5.0, 5.0).dpi(100.0);
        let ax_u = fig_upper.add_subplot(1, 1, 1);
        fig_upper.with_axes(ax_u, |ax| {
            ax.imshow(&data, 3, 2).origin(ImageOrigin::Upper);
        });
        let lu = compute_layout(&fig_upper, &engine).unwrap();
        let ru = &lu.axes[0];
        assert_eq!(ru.data_ylim, (2.5, -0.5));
        let y_row0_u = ru.viewport.data_to_display(Point2::new(0.0, 0.0)).y;
        let y_row2_u = ru.viewport.data_to_display(Point2::new(0.0, 2.0)).y;
        assert!(
            y_row0_u < y_row2_u,
            "Upper origin: row 0 must sit above row 2"
        );
        assert!(y_row0_u < ru.plot_bbox.center().y && y_row2_u > ru.plot_bbox.center().y);

        let mut fig_lower = Figure::new().size_inches(5.0, 5.0).dpi(100.0);
        let ax_l = fig_lower.add_subplot(1, 1, 1);
        fig_lower.with_axes(ax_l, |ax| {
            ax.imshow(&data, 3, 2).origin(ImageOrigin::Lower);
        });
        let ll = compute_layout(&fig_lower, &engine).unwrap();
        let rl = &ll.axes[0];
        assert_eq!(rl.data_ylim, (-0.5, 2.5));
        let y_row0_l = rl.viewport.data_to_display(Point2::new(0.0, 0.0)).y;
        let y_row2_l = rl.viewport.data_to_display(Point2::new(0.0, 2.0)).y;
        assert!(
            y_row0_l > y_row2_l,
            "Lower origin: row 0 must sit below row 2"
        );
    }

    #[test]
    fn custom_xticks_yticks_and_dimension_mismatch() {
        let engine = TextEngine::bundled();

        let mut fig = Figure::new().size_inches(6.0, 4.0).dpi(100.0);
        let ax = fig.add_subplot(1, 1, 1);
        fig.with_axes(ax, |ax| {
            ax.bar([0.0, 1.0, 2.0], [10.0, 20.0, 15.0]);
            ax.set_xticks(
                vec![0.0, 1.0, 2.0],
                Some(vec!["Q1".into(), "Q2".into(), "Q3".into()]),
            );
            ax.set_yticks(vec![0.0, 10.0, 20.0], None);
        });
        let layout = compute_layout(&fig, &engine).unwrap();
        let x_labels: Vec<&str> = layout.axes[0]
            .x_ticks
            .iter()
            .map(|t| t.label.text.as_str())
            .collect();
        assert_eq!(x_labels, vec!["Q1", "Q2", "Q3"]);
        let y_labels: Vec<&str> = layout.axes[0]
            .y_ticks
            .iter()
            .map(|t| t.label.text.as_str())
            .collect();
        assert_eq!(y_labels, vec!["0", "10", "20"]);

        // Mismatched labels length returns DimensionMismatch instead of panicking.
        let mut fig_bad = Figure::new();
        let ax_b = fig_bad.add_subplot(1, 1, 1);
        fig_bad.with_axes(ax_b, |ax| {
            ax.set_xticks(vec![0.0, 1.0], Some(vec!["only_one".into()]));
        });
        assert!(matches!(
            compute_layout(&fig_bad, &engine),
            Err(Error::DimensionMismatch { x_len: 2, y_len: 1 })
        ));
    }

    #[test]
    fn suptitle_reserves_top_margin_and_never_overlaps_titles() {
        let engine = TextEngine::bundled();
        let mut fig = Figure::new()
            .size_inches(10.0, 5.0)
            .dpi(120.0)
            .with_suptitle("Quarterly Performance Overview");
        let a1 = fig.add_subplot(1, 2, 1);
        let a2 = fig.add_subplot(1, 2, 2);
        fig.with_axes(a1, |ax| {
            ax.plot([0.0, 1.0, 2.0], [1.0, 3.0, 2.0]);
            ax.set_title("Region A").set_xlabel("X").set_ylabel("Y");
        });
        fig.with_axes(a2, |ax| {
            ax.plot([0.0, 1.0, 2.0], [2.0, 1.0, 4.0]);
            ax.set_title("Region B").set_xlabel("X").set_ylabel("Y");
        });

        let layout = compute_layout(&fig, &engine).unwrap();
        assert!(layout.suptitle.is_some());
        let boxes = layout.all_text_bboxes(&engine);
        let st_box = boxes
            .iter()
            .find(|(n, _)| n == "figure.suptitle")
            .expect("suptitle bbox must be included in all_text_bboxes")
            .1;
        assert!(
            (st_box.center().x - layout.width_px * 0.5).abs() < 2.0,
            "suptitle should be horizontally centered"
        );
        for i in 0..boxes.len() {
            for j in (i + 1)..boxes.len() {
                let (ref na, ba) = boxes[i];
                let (ref nb, bb) = boxes[j];
                assert!(
                    !ba.intersects(bb),
                    "suptitle layout collision between {na} ({ba:?}) and {nb} ({bb:?})"
                );
            }
        }
    }
}
