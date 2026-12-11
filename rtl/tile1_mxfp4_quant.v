`default_nettype none

module tt_um_mxfp4_quant (
    input  wire [7:0] ui_in,
    output wire [7:0] uo_out,
    input  wire [7:0] uio_in,
    output wire [7:0] uio_out,
    output wire [7:0] uio_oe,
    input  wire       ena,
    input  wire       clk,
    input  wire       rst_n
);

  localparam [1:0] OP_CLEAR = 2'b00;
  localparam [1:0] OP_PASS1 = 2'b01;
  localparam [1:0] OP_PASS2 = 2'b10;
  localparam [1:0] OP_META  = 2'b11;

  wire [1:0] op_mode    = ui_in[1:0];
  wire       cfg_midmax = ui_in[2];
  wire       cfg_fmt    = ui_in[3];
  wire       cfg_ozaki  = ui_in[4];
  wire       bus_dir    = ui_in[5];
  wire       bus_strobe = ui_in[6];
  wire       blk_commit = ui_in[7];

  reg [6:0]  absmax;
  reg [2:0]  shift_reg;
  reg [7:0]  sat_count;
  reg [11:0] err_e2m1;
  reg [11:0] err_int4;
  reg [3:0]  q_nibble;
  reg        q_valid;
  reg        scale_ready;
  reg [1:0]  meta_idx;
  reg        bus_strobe_d;
  reg        blk_commit_d;

  wire bus_strobe_rise = bus_strobe && !bus_strobe_d;
  wire blk_commit_rise = blk_commit && !blk_commit_d;

  wire       in_sign = uio_in[7];
  wire [6:0] neg_mag = 7'd0 - uio_in[6:0];
  wire [6:0] in_mag  = (uio_in == 8'h80) ? 7'd127 : (in_sign ? neg_mag : uio_in[6:0]);

  reg [2:0] lead_idx;
  reg [1:0] hi2;
  always @(*) begin
    if (absmax[6]) begin
      lead_idx = 3'd6;
      hi2      = absmax[5:4];
    end else if (absmax[5]) begin
      lead_idx = 3'd5;
      hi2      = absmax[4:3];
    end else if (absmax[4]) begin
      lead_idx = 3'd4;
      hi2      = absmax[3:2];
    end else if (absmax[3]) begin
      lead_idx = 3'd3;
      hi2      = absmax[2:1];
    end else if (absmax[2]) begin
      lead_idx = 3'd2;
      hi2      = absmax[1:0];
    end else if (absmax[1]) begin
      lead_idx = 3'd1;
      hi2      = 2'b00;
    end else begin
      lead_idx = 3'd0;
      hi2      = 2'b00;
    end
  end

  wire [2:0] base_shift  = (lead_idx >= 3'd2) ? (lead_idx - 3'd2) : 3'd0;
  wire       midmax_bump = cfg_midmax && (lead_idx >= 3'd2) && (hi2 == 2'b11);
  wire [2:0] calc_shift  = base_shift + {2'b00, midmax_bump};

  wire [8:0] scaled = {in_mag, 2'b00} >> shift_reg;

  reg sticky;
  always @(*) begin
    case (shift_reg)
      3'd3:    sticky = in_mag[0];
      3'd4:    sticky = |in_mag[1:0];
      3'd5:    sticky = |in_mag[2:0];
      default: sticky = 1'b0;
    endcase
  end

  wire e2m1_sat = (scaled > 9'd24) || ((scaled == 9'd24) && sticky);

  reg [2:0] e2m1_mag;
  reg [4:0] deq_e2m1;
  always @(*) begin
    if ((scaled == 9'd0) || ((scaled == 9'd1) && !sticky)) begin
      e2m1_mag = 3'b000;
      deq_e2m1 = 5'd0;
    end else if (((scaled == 9'd1) && sticky) || (scaled == 9'd2)) begin
      e2m1_mag = 3'b001;
      deq_e2m1 = 5'd2;
    end else if (((scaled >= 9'd3) && (scaled <= 9'd4)) || ((scaled == 9'd5) && !sticky)) begin
      e2m1_mag = 3'b010;
      deq_e2m1 = 5'd4;
    end else if (((scaled == 9'd5) && sticky) || (scaled == 9'd6)) begin
      e2m1_mag = 3'b011;
      deq_e2m1 = 5'd6;
    end else if (((scaled >= 9'd7) && (scaled <= 9'd9)) || ((scaled == 9'd10) && !sticky)) begin
      e2m1_mag = 3'b100;
      deq_e2m1 = 5'd8;
    end else if (((scaled == 9'd10) && sticky) || ((scaled >= 9'd11) && (scaled <= 9'd13))) begin
      e2m1_mag = 3'b101;
      deq_e2m1 = 5'd12;
    end else if (((scaled >= 9'd14) && (scaled <= 9'd19)) || ((scaled == 9'd20) && !sticky)) begin
      e2m1_mag = 3'b110;
      deq_e2m1 = 5'd16;
    end else begin
      e2m1_mag = 3'b111;
      deq_e2m1 = 5'd24;
    end
  end

  wire [3:0] e2m1_nib = {in_sign, e2m1_mag};

  wire [1:0] frac     = scaled[1:0];
  wire       int4_up  = (frac > 2'd2) || ((frac == 2'd2) && (sticky || scaled[2]));
  wire [6:0] int4_rnd = scaled[8:2] + {6'd0, int4_up};
  wire       int4_sat = (int4_rnd > 7'd7);
  wire [2:0] int4_mag = int4_sat ? 3'd7 : int4_rnd[2:0];
  wire [3:0] int4_nib = (int4_mag == 3'd0) ? 4'd0 : (in_sign ? (4'd0 - {1'b0, int4_mag}) : {1'b0, int4_mag});
  wire [4:0] deq_int4 = {int4_mag, 2'b00};

  wire [4:0] x_fp     = (scaled > 9'd31) ? 5'd31 : scaled[4:0];
  wire [4:0] diff_e2  = (x_fp >= deq_e2m1) ? (x_fp - deq_e2m1) : (deq_e2m1 - x_fp);
  wire [4:0] diff_i4  = (x_fp >= deq_int4) ? (x_fp - deq_int4) : (deq_int4 - x_fp);

  wire [12:0] next_err_e2 = {1'b0, err_e2m1} + {8'd0, diff_e2};
  wire [12:0] next_err_i4 = {1'b0, err_int4} + {8'd0, diff_i4};

  wire [3:0] ozaki_nib = cfg_fmt ? uio_in[3:0] : uio_in[7:4];
  wire [3:0] sel_nib   = cfg_ozaki ? ozaki_nib : (cfg_fmt ? int4_nib : e2m1_nib);
  wire       sel_sat   = cfg_ozaki ? 1'b0 : (cfg_fmt ? int4_sat : e2m1_sat);

  always @(posedge clk) begin
    if (!rst_n) begin
      absmax       <= 7'd0;
      shift_reg    <= 3'd0;
      sat_count    <= 8'd0;
      err_e2m1     <= 12'd0;
      err_int4     <= 12'd0;
      q_nibble     <= 4'd0;
      q_valid      <= 1'b0;
      scale_ready  <= 1'b0;
      meta_idx     <= 2'd0;
      bus_strobe_d <= 1'b0;
      blk_commit_d <= 1'b0;
    end else begin
      bus_strobe_d <= bus_strobe;
      blk_commit_d <= blk_commit;

      if (op_mode == OP_CLEAR) begin
        absmax      <= 7'd0;
        shift_reg   <= 3'd0;
        sat_count   <= 8'd0;
        err_e2m1    <= 12'd0;
        err_int4    <= 12'd0;
        q_nibble    <= 4'd0;
        q_valid     <= 1'b0;
        scale_ready <= 1'b0;
        meta_idx    <= 2'd0;
      end else begin
        if (op_mode != OP_META)
          meta_idx <= 2'd0;

        if (blk_commit_rise) begin
          shift_reg   <= calc_shift;
          sat_count   <= 8'd0;
          err_e2m1    <= 12'd0;
          err_int4    <= 12'd0;
          scale_ready <= 1'b1;
          q_valid     <= 1'b0;
          meta_idx    <= 2'd0;
        end else if (op_mode == OP_PASS1) begin
          q_valid <= 1'b0;
          if (bus_strobe_rise && !bus_dir) begin
            if (in_mag > absmax)
              absmax <= in_mag;
          end
        end else if (op_mode == OP_PASS2) begin
          if (bus_strobe_rise && !bus_dir) begin
            q_nibble <= sel_nib;
            q_valid  <= 1'b1;
            if (!cfg_ozaki) begin
              err_e2m1 <= next_err_e2[12] ? 12'hFFF : next_err_e2[11:0];
              err_int4 <= next_err_i4[12] ? 12'hFFF : next_err_i4[11:0];
              if (sel_sat && (sat_count != 8'hFF))
                sat_count <= sat_count + 8'd1;
            end
          end
        end else begin
          if (bus_strobe_rise && bus_dir)
            meta_idx <= meta_idx + 2'd1;
        end
      end
    end
  end

  wire       best_fmt = (err_int4 < err_e2m1);
  wire [7:0] e8m0     = 8'd127 + {5'd0, shift_reg};

  assign uo_out[3:0] = q_nibble;
  assign uo_out[4]   = q_valid;
  assign uo_out[5]   = best_fmt;
  assign uo_out[6]   = (absmax == 7'd0);
  assign uo_out[7]   = scale_ready;

  assign uio_out = (meta_idx == 2'd0) ? e8m0 :
                   (meta_idx == 2'd1) ? {1'b0, absmax} :
                   (meta_idx == 2'd2) ? sat_count :
                                        {7'd0, best_fmt};
  assign uio_oe  = {8{bus_dir}};

  wire _unused = &{ena, 1'b0};

endmodule
